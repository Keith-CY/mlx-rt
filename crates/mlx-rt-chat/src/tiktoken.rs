//! A byte-pair tokenizer in tiktoken's file format: `tiktoken.model`, one token per line as its
//! bytes in base64 and its rank, which is its id. What tiktoken's `Encoding` does with it, written
//! out: the text is cut by a pattern, and each piece's bytes are merged pair by pair, the pair of
//! lowest rank first. Special tokens have ids after the ranks and are found in the text before it
//! is cut, or are not looked for at all, for text that must not be able to write one.
use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;

use crate::text::Failure;

pub(crate) struct Tiktoken {
    ranks: HashMap<Vec<u8>, u32>,
    /// The bytes of every id: the ranked tokens, then the special ones
    bytes: Vec<Vec<u8>>,
    /// The special tokens by their first byte, the longest first
    specials: HashMap<u8, Vec<(Vec<u8>, u32)>>,
    by_name: HashMap<String, u32>,
    /// The ids `decode` leaves out
    hidden: Vec<bool>,
    pattern: Regex,
}

/// Standard base64 with padding, as tiktoken's files have it.
fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut count) = (0u32, 0);
    for &byte in text {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => continue,
            _ => return None,
        };
        bits = (bits << 6) | value as u32;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

impl Tiktoken {
    /// From the contents of a `tiktoken.model`, the pattern that cuts a text into pieces, and the
    /// special tokens: `(text, id, hidden)`, with ids from the number of ranks on; `hidden` ones
    /// are left out of decoded text.
    pub(crate) fn new(file: &[u8], pattern: &str, special: &[(String, u32, bool)]) -> Result<Tiktoken, Failure> {
        let mut ranks = HashMap::new();
        let mut bytes: Vec<Vec<u8>> = Vec::new();
        for line in file.split(|&byte| byte == b'\n').filter(|line| !line.is_empty()) {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            let space = line.iter().position(|&byte| byte == b' ').ok_or("a line without a rank")?;
            let token = base64(&line[..space]).ok_or("a token that is not base64")?;
            let rank: u32 = std::str::from_utf8(&line[space + 1..])?.trim().parse()?;
            if rank as usize != bytes.len() {
                return Err(format!("rank {rank} on line {}: the ranks must count up from 0", bytes.len() + 1).into());
            }
            ranks.insert(token.clone(), rank);
            bytes.push(token);
        }
        let ranked = bytes.len();
        let count = special.iter().map(|(_, id, _)| *id as usize + 1).max().unwrap_or(ranked).max(ranked);
        bytes.resize(count, Vec::new());
        let mut hidden = vec![false; count];
        let (mut specials, mut by_name) = (HashMap::<u8, Vec<(Vec<u8>, u32)>>::new(), HashMap::new());
        for (text, id, hide) in special {
            if (*id as usize) < ranked || text.is_empty() {
                return Err(format!("the special token {text:?} with id {id}, among {ranked} ranked tokens").into());
            }
            bytes[*id as usize] = text.as_bytes().to_vec();
            hidden[*id as usize] = *hide;
            specials.entry(text.as_bytes()[0]).or_default().push((text.as_bytes().to_vec(), *id));
            by_name.insert(text.clone(), *id);
        }
        for list in specials.values_mut() {
            list.sort_by_key(|entry| std::cmp::Reverse(entry.0.len()));
        }
        Ok(Tiktoken { ranks, bytes, specials, by_name, hidden, pattern: Regex::new(pattern)? })
    }

    pub(crate) fn from_file(path: &Path, pattern: &str, special: &[(String, u32, bool)]) -> Result<Tiktoken, Failure> {
        let file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Tiktoken::new(&file, pattern, special).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The bytes of every token by id, and the number of ranked tokens: the ids from there on
    /// are the special tokens'.
    pub(crate) fn tokens(&self) -> (&[Vec<u8>], usize) {
        (&self.bytes, self.ranks.len())
    }

    /// The id of a special token.
    pub(crate) fn special(&self, text: &str) -> Option<u32> {
        self.by_name.get(text).copied()
    }

    /// The ids of a piece's bytes: the adjacent pair of lowest rank is merged until none is left
    /// that is a token.
    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), Failure> {
        if let Some(&rank) = self.ranks.get(piece) {
            out.push(rank);
            return Ok(());
        }
        // the start of each part; a part ends where the next starts
        let mut starts: Vec<usize> = (0..=piece.len()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..starts.len().saturating_sub(2) {
                if let Some(&rank) = self.ranks.get(&piece[starts[i]..starts[i + 2]]) {
                    if best.is_none_or(|(least, _)| rank < least) {
                        best = Some((rank, i));
                    }
                }
            }
            match best {
                Some((_, i)) => drop(starts.remove(i + 1)),
                None => break,
            }
        }
        for part in starts.windows(2) {
            let bytes = &piece[part[0]..part[1]];
            out.push(*self.ranks.get(bytes).ok_or_else(|| format!("no token for the byte {:#04x}", bytes[0]))?);
        }
        Ok(())
    }

    fn ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Failure> {
        for found in self.pattern.find_iter(text) {
            let found = found?;
            self.merge(&text.as_bytes()[found.start()..found.end()], out)?;
        }
        Ok(())
    }

    /// The ids of `text`. With `special`, a special token written in the text is its id;
    /// without, it is the text it is written with.
    pub(crate) fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, Failure> {
        let mut out = Vec::new();
        if !special || self.specials.is_empty() {
            self.ordinary(text, &mut out)?;
            return Ok(out);
        }
        let bytes = text.as_bytes();
        let (mut from, mut at) = (0, 0);
        while at < bytes.len() {
            let found = self
                .specials
                .get(&bytes[at])
                .and_then(|list| list.iter().find(|(token, _)| bytes[at..].starts_with(token)));
            match found {
                Some((token, id)) => {
                    self.ordinary(&text[from..at], &mut out)?;
                    out.push(*id);
                    at += token.len();
                    from = at;
                }
                None => at += 1,
            }
        }
        self.ordinary(&text[from..], &mut out)?;
        Ok(out)
    }

    /// The text of `ids`; bytes that are not UTF-8 become the replacement character. Without
    /// `all`, the hidden special tokens are left out.
    pub(crate) fn decode(&self, ids: &[u32], all: bool) -> Result<String, Failure> {
        let mut bytes = Vec::new();
        for &id in ids {
            let token = self.bytes.get(id as usize).ok_or_else(|| format!("no token {id}"))?;
            if all || !self.hidden[id as usize] {
                bytes.extend_from_slice(token);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of the 256 bytes and a few merges, in the file's format.
    fn small() -> Tiktoken {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let encode = |bytes: &[u8]| -> String {
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let n = chunk.iter().fold(0u32, |n, &b| (n << 8) | b as u32) << (8 * (3 - chunk.len()));
                for i in 0..4 {
                    match i <= chunk.len() {
                        true => out.push(TABLE[(n >> (18 - 6 * i) & 63) as usize] as char),
                        false => out.push('='),
                    }
                }
            }
            out
        };
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
        for merged in ["ab", "bc", "abc", " a", "cd", "\u{4f60}", "\n\n"] {
            tokens.push(merged.as_bytes().to_vec());
        }
        let file: String =
            tokens.iter().enumerate().map(|(rank, token)| format!("{} {rank}\n", encode(token))).collect();
        let pattern = r"[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let special = [("<|end|>".to_string(), 263, true), ("<think>".to_string(), 264, false)];
        Tiktoken::new(file.as_bytes(), pattern, &special).unwrap()
    }

    #[test]
    fn the_pair_of_lowest_rank_merges_first() {
        let bpe = small();
        // "abcd": ab (256) before bc (257) and cd (260), then abc (258) of ab and c
        assert_eq!(bpe.encode("abcd", false).unwrap(), [258, b'd' as u32]);
        assert_eq!(bpe.encode("bcd", false).unwrap(), [257, b'd' as u32]);
        // a token is reached by merging pairs, or by being the whole piece: the three bytes of
        // this character are a token, and no two of them are
        assert_eq!(bpe.encode("\u{4f60}", false).unwrap(), [261]);
        assert_eq!(bpe.encode("\u{4f60}\u{597d}", false).unwrap(), [0xe4, 0xbd, 0xa0, 0xe5, 0xa5, 0xbd]);
        assert_eq!(bpe.encode("", true).unwrap(), [] as [u32; 0]);
    }

    #[test]
    fn the_bytes_of_the_ranked_tokens() {
        let bpe = small();
        let (bytes, ranked) = bpe.tokens();
        assert_eq!((ranked, bytes.len()), (263, 265));
        assert_eq!(
            (&bytes[0xe4][..], &bytes[258][..], &bytes[261][..]),
            (&[0xe4u8][..], &b"abc"[..], "\u{4f60}".as_bytes())
        );
        // from there on the special tokens, by their names
        assert_eq!(&bytes[263][..], b"<|end|>");
    }

    #[test]
    fn special_tokens_are_ids_only_when_asked_for() {
        let bpe = small();
        let text = "ab<|end|><think>cd<|end";
        let ids = bpe.encode(text, true).unwrap();
        assert_eq!(ids[..3], [256, 263, 264]);
        assert_eq!(bpe.decode(&ids, true).unwrap(), text);
        assert_eq!(bpe.decode(&ids, false).unwrap(), "ab<think>cd<|end");
        let plain = bpe.encode(text, false).unwrap();
        assert!(plain.iter().all(|&id| id < 263));
        assert_eq!(bpe.decode(&plain, false).unwrap(), text);
        assert_eq!(bpe.special("<think>"), Some(264));
        // half a character decodes to the replacement character
        assert_eq!(bpe.decode(&[0xe4, 0xbd], false).unwrap(), "\u{fffd}");
    }
}
