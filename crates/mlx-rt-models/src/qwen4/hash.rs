//! The rows of the n-gram table a position reads: a hash of the position's token and the tokens
//! before it, per hash head.
//!
//! The arithmetic is that of the reference implementation (mlx-vlm,
//! `mlx_vlm/models/qwen4_exp/language.py`, `Qwen4ExpNGramEmbedding`; MIT license, Copyright
//! Prince Canuma and contributors, https://github.com/Blaizzy/mlx-vlm): multipliers from the seed
//! through a splitmix64 sequence, one table per head whose number of rows is a prime, and a
//! context that never reaches across an end-of-sequence token.
use super::config::Config;

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(GOLDEN);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// The hash of one n-gram table: which rows a position reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHash {
    /// One odd multiplier per token of the n-gram, the position's own first
    multipliers: Vec<u64>,
    /// The rows of each head's table, a prime
    sizes: Vec<u64>,
    /// The first row of each head's table among all the rows
    offsets: Vec<u64>,
    heads_per_ngram: usize,
    eos: u32,
}

impl NgramHash {
    /// The hash of the `order`-th table of a model (its layers with a table counted from zero).
    pub fn new(config: &Config, order: usize) -> NgramHash {
        let heads = config.table_heads() as usize;
        let bound = (i64::MAX as u64 / (config.vocab_size.max(1) as u64) / 2).max(1);
        let start = (config.seed.wrapping_add(10007 * order as i64)) as u64;
        let multipliers = (0..config.ngram_size as u64)
            .map(|i| 2 * (splitmix64(start.wrapping_add(GOLDEN.wrapping_mul(i + 1))) % bound) + 1)
            .collect();
        // the primes from the base on, those of the tables before this one left out
        let mut sizes = Vec::with_capacity(heads);
        let mut n = config.ngram_vocab_base as u64 - 1;
        for index in 0..(order + 1) * heads {
            n += 1;
            while !is_prime(n) {
                n += 1;
            }
            if index >= order * heads {
                sizes.push(n);
            }
        }
        let mut offsets = Vec::with_capacity(heads);
        let mut total = 0;
        for size in &sizes {
            offsets.push(total);
            total += size;
        }
        NgramHash {
            multipliers,
            sizes,
            offsets,
            heads_per_ngram: config.heads_per_ngram as usize,
            eos: config.eos_token,
        }
    }

    /// The hash heads: the rows a position reads.
    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    /// The tokens before a position that its rows depend on.
    pub fn context(&self) -> usize {
        self.multipliers.len() - 1
    }

    /// The rows of each head's table.
    pub fn sizes(&self) -> &[u64] {
        &self.sizes
    }

    /// The first row of each head's table among the rows of all of them.
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// The multiplier of each token of an n-gram, the position's own token first.
    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    /// The rows of all the heads' tables together.
    pub fn rows(&self) -> u64 {
        self.sizes.iter().sum()
    }

    /// Appends the rows of every token of `tokens`, [`NgramHash::heads`] for each in the order of
    /// the heads, to `rows`. `before` has the tokens just before the first, oldest first: as many
    /// as [`NgramHash::context`], or fewer where the text has fewer, in which case the text
    /// starts there. The start of the text counts as an end-of-sequence token, and a context
    /// stops at the nearest one.
    #[allow(clippy::needless_range_loop)]
    pub fn rows_of(&self, before: &[u32], tokens: &[u32], rows: &mut Vec<u64>) {
        let context = self.context();
        let before = &before[before.len().saturating_sub(context)..];
        // the token `back` places before position `at` of `tokens`
        let earlier = |at: usize, back: usize| -> Option<u32> {
            match at >= back {
                true => Some(tokens[at - back]),
                false => (before.len() + at).checked_sub(back).map(|index| before[index]),
            }
        };
        rows.reserve(tokens.len() * self.heads());
        for at in 0..tokens.len() {
            let mut mixed = 0u64;
            let mut cut = false;
            for (back, multiplier) in self.multipliers.iter().enumerate() {
                let token = match back {
                    0 => tokens[at],
                    _ => {
                        let token = earlier(at, back).filter(|_| !cut).unwrap_or(self.eos);
                        cut |= token == self.eos;
                        token
                    }
                };
                mixed ^= (token as u64).wrapping_mul(*multiplier);
                if back >= 1 {
                    for head in (back - 1) * self.heads_per_ngram..back * self.heads_per_ngram {
                        rows.push(mixed % self.sizes[head] + self.offsets[head]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config::from_json(
            r#"{"hidden_size": 2048, "num_hidden_layers": 4, "vocab_size": 248320, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "hc_count": 4, "hc_lowrank": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256,
            "num_experts_per_tok": 8, "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000, "split_ngram_parts": 128, "eos_token_id": 248044}"#,
        )
        .unwrap()
    }

    #[test]
    fn the_tables_have_the_primes_after_the_base() {
        let hash = NgramHash::new(&config(), 0);
        assert_eq!(hash.heads(), 16);
        assert_eq!(&hash.sizes()[..4], &[10_000_019, 10_000_079, 10_000_103, 10_000_121]);
        assert!(hash.sizes().windows(2).all(|pair| pair[0] < pair[1]));
        assert!(hash.sizes().iter().all(|&n| is_prime(n)));
        // the second table of a model goes on from the first one's primes
        let second = NgramHash::new(&config(), 1);
        assert!(second.sizes()[0] > hash.sizes()[15]);
        assert!(hash.multipliers.iter().all(|m| m % 2 == 1));
    }

    /// The rows of a position written out as the reference computes them: the bigram heads from
    /// `x*M0 ^ c1*M1`, the trigram heads from that `^ c2*M2`, where `c1` is the token before (an
    /// end-of-sequence token at the start) and `c2` the one before that unless `c1` ended a text.
    fn direct(hash: &NgramHash, x: u32, c1: u32, c2: u32) -> Vec<u64> {
        let m = &hash.multipliers;
        let two = (x as u64).wrapping_mul(m[0]) ^ (c1 as u64).wrapping_mul(m[1]);
        let three = two ^ (c2 as u64).wrapping_mul(m[2]);
        (0..16).map(|h| if h < 8 { two } else { three } % hash.sizes[h] + hash.offsets[h]).collect()
    }

    #[test]
    fn a_context_stops_at_the_start_and_at_an_end_of_sequence_token() {
        let hash = NgramHash::new(&config(), 0);
        let eos = 248044;
        let tokens = [5u32, 77, eos, 9, 1234, eos, eos, 3];
        let mut rows = Vec::new();
        hash.rows_of(&[], &tokens, &mut rows);
        assert_eq!(rows.len(), tokens.len() * 16);
        let expect = [
            (5, eos, eos),  // the start of the text
            (77, 5, eos),   // one token before it, then the start
            (eos, 77, 5),   // the token itself may be the end of a text
            (9, eos, eos),  // right after one: nothing before it counts
            (1234, 9, eos), // the trigram stops at it
            (eos, 1234, 9),
            (eos, eos, eos),
            (3, eos, eos),
        ];
        for (at, &(x, c1, c2)) in expect.iter().enumerate() {
            assert_eq!(&rows[at * 16..(at + 1) * 16], &direct(&hash, x, c1, c2)[..], "position {at}");
        }
        let total = hash.rows();
        assert!(rows.iter().all(|&row| row < total));
    }

    #[test]
    fn a_text_read_in_pieces_reads_the_rows_it_reads_at_once() {
        let hash = NgramHash::new(&config(), 0);
        let eos = 248044;
        let tokens: Vec<u32> = (0..97u32)
            .map(|i| if i % 13 == 5 || i == 40 || i == 41 { eos } else { (i * 7919 + 13) % 240_000 })
            .collect();
        let mut whole = Vec::new();
        hash.rows_of(&[], &tokens, &mut whole);
        for piece in [1usize, 2, 3, 7, 32] {
            let mut rows = Vec::new();
            let mut at = 0;
            while at < tokens.len() {
                let end = (at + piece).min(tokens.len());
                // the batcher gives the two tokens before the piece, or the one, or none
                hash.rows_of(&tokens[at.saturating_sub(2)..at], &tokens[at..end], &mut rows);
                at = end;
            }
            assert_eq!(rows, whole, "pieces of {piece}");
        }
        // more tokens before than the context needs are ignored
        let mut rows = Vec::new();
        hash.rows_of(&tokens[..50], &tokens[50..], &mut rows);
        assert_eq!(rows[..], whole[50 * 16..]);
    }
}
