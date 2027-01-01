//! How far Qwen4's distributions of the next token are from a reference's, over a text: the
//! Kullback-Leibler divergence at every scored position, in the file format of llama.cpp's
//! `llama-perplexity --kl-divergence-base`, so that a GGUF quantization run there and a checkpoint
//! run here are scored against the same reference.
//!
//! ```text
//! kl --model <reference directory> --write-base <file> --tokens <file> [--ctx 2048] [--chunks N] [--piece 512]
//! kl --model <directory> --base <file> [--chunks N] [--piece 512] [--out <file.json>]
//!    [--trellis-dense]
//! ```
//!
//! - `--trellis-dense`: experts the checkpoint has in trellis codes are decoded whole when it is
//!   loaded, in place of as each pass picks them
//!   ([`Config::experts_trellis_dense`](mlx_rt_models::qwen4::config::Config)).
//! - `--tokens`: the text's token ids, little-endian uint32. It is cut into `--chunks` chunks of
//!   `--ctx` tokens (as many as there are by default); each chunk is read from an empty cache, in
//!   pieces of `--piece` tokens, and the distributions after its positions `ctx / 2` to `ctx - 2`
//!   are scored, as llama.cpp scores them.
//! - `--write-base`: the reference's log-probabilities of those positions, each row packed in 16
//!   bits as llama.cpp packs it (a scale and the lowest log-probability kept, 16 nats under the
//!   highest), after the token ids.
//! - `--base`: scores the model against such a file, written here or by llama.cpp: the mean
//!   divergence over the rows (only the reference's log-probabilities above -16 count, as
//!   llama.cpp counts them), its percentiles, how often the most likely token is the
//!   reference's, the perplexity of both, and the root mean square of the difference of the
//!   probability given to the next token, with the names llama.cpp prints them under.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::nn::log_softmax;
use mlx_rt::serve::{Batch, BatchSequence, PagedCache};
use mlx_rt::{eval_all, where_, Array, Dtype, Error, Parameters, Result, StoredArrays};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::TableOptions;
use mlx_rt_models::Checkpoint;
use serde_json::json;

const BLOCK: i32 = 32;

fn io(what: impl std::fmt::Display) -> impl FnOnce(std::io::Error) -> Error {
    move |e| Error::new(format!("{what}: {e}"))
}

/// The header of a file of log-probabilities: the chunk length, the vocabulary, the chunks and
/// their tokens.
struct Header {
    ctx: usize,
    vocab: usize,
    tokens: Vec<u32>,
}

impl Header {
    fn chunks(&self) -> usize {
        self.tokens.len() / self.ctx
    }

    /// The 16-bit words of one row: two float32 (the scale and the lowest log-probability) and
    /// the vocabulary, padded to an even count
    fn words(&self) -> usize {
        2 * self.vocab.div_ceil(2) + 4
    }

    fn write(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(b"_logits_").map_err(io("writing"))?;
        out.write_all(&(self.ctx as u32).to_le_bytes()).map_err(io("writing"))?;
        out.write_all(&(self.vocab as i32).to_le_bytes()).map_err(io("writing"))?;
        out.write_all(&(self.chunks() as i32).to_le_bytes()).map_err(io("writing"))?;
        for &token in &self.tokens {
            out.write_all(&(token as i32).to_le_bytes()).map_err(io("writing"))?;
        }
        Ok(())
    }

    fn read(input: &mut impl Read) -> Result<Header> {
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic).map_err(io("reading"))?;
        if &magic != b"_logits_" {
            return Err(Error::new("not a file of log-probabilities (no _logits_ at its start)"));
        }
        let mut word = [0u8; 4];
        let mut next = |input: &mut dyn Read| -> Result<u32> {
            input.read_exact(&mut word).map_err(io("reading"))?;
            Ok(u32::from_le_bytes(word))
        };
        let ctx = next(&mut *input)? as usize;
        let vocab = next(&mut *input)? as usize;
        let chunks = next(&mut *input)? as usize;
        let mut bytes = vec![0u8; ctx * chunks * 4];
        input.read_exact(&mut bytes).map_err(io("reading the tokens"))?;
        let tokens = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Ok(Header { ctx, vocab, tokens })
    }
}

/// One sequence through a paged cache, read piece by piece from its start.
struct Reader<'a> {
    model: &'a Model,
    piece: usize,
}

impl Reader<'_> {
    /// The float32 logits after every position of `inputs` from `first` on, a piece at a time:
    /// `each` gets the position of the piece's first row and the logits of its rows.
    fn read(&self, inputs: &[u32], first: usize, mut each: impl FnMut(usize, Array) -> Result<()>) -> Result<()> {
        let blocks = (inputs.len() as u32).div_ceil(BLOCK as u32) + 1;
        let mut cache = PagedCache::new(self.model.served_layers(), BLOCK, blocks, 1)?;
        let table: Vec<u32> = (0..blocks).map(|_| cache.allocate().expect("a block")).collect();
        let context = self.model.config.context();
        let mut position: usize = 0;
        for chunk in inputs.chunks(self.piece) {
            let mut batch = Batch::new(BLOCK);
            batch.push(BatchSequence {
                tokens: chunk,
                position: position as i32,
                table: &table,
                slot: 0,
                fresh: position == 0,
                sample: false,
                bidirectional: &[],
            })?;
            batch.set_history(0, &inputs[position.saturating_sub(context)..position])?;
            let hidden = {
                let mut view = cache.view(&batch)?;
                self.model.hidden_batch(&batch, &mut view)?
            };
            let end = position + chunk.len();
            if end > first {
                let from = first.saturating_sub(position);
                let rows = hidden.range(0, from as i32..chunk.len() as i32)?;
                let logits = self.model.final_logits(&rows)?.astype(Dtype::Float32)?;
                let mut arrays = cache.arrays();
                arrays.extend(cache.state_arrays());
                arrays.push(&logits);
                eval_all(&arrays)?;
                each(position + from, logits)?;
            } else {
                let mut arrays = cache.arrays();
                arrays.extend(cache.state_arrays());
                eval_all(&arrays)?;
            }
            position = end;
        }
        Ok(())
    }
}

/// llama.cpp's packing of a row of logits: the highest logit, the lowest kept (16 under it), the
/// log of the sum, and the words.
fn pack(logits: &Array, vocab: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<u16>)> {
    let max = logits.max(Some(-1), true)?;
    let floor = max.sub(&Array::scalar(16f32)?)?;
    let min = logits.min(Some(-1), true)?.maximum(&floor)?;
    let lse = logits.sub(&max)?.exp()?.sum(Some(-1), true)?.log()?;
    let min_log_prob = min.sub(&max)?.sub(&lse)?;
    let scale = max.sub(&min)?.div(&Array::scalar(65535f32)?)?;
    let safe = where_(&scale.gt(&Array::scalar(0f32)?)?, &scale, &Array::scalar(1f32)?)?;
    let q = logits.sub(&min)?.div(&safe)?.round(0)?;
    let q = where_(&logits.gt(&min)?, &q, &Array::scalar(0f32)?)?;
    let q = where_(&scale.gt(&Array::scalar(0f32)?)?, &q, &Array::scalar(0f32)?)?.astype(Dtype::Uint16)?;
    eval_all(&[&scale, &min_log_prob, &q])?;
    let words = q.to_vec::<u16>()?;
    assert_eq!(words.len() % vocab, 0);
    Ok((scale.reshape(&[-1])?.to_vec_f32()?, min_log_prob.reshape(&[-1])?.to_vec_f32()?, words))
}

/// Running sums of the scores, as llama.cpp keeps them.
#[derive(Default)]
struct Sums {
    kld: Vec<f32>,
    nll: f64,
    nll2: f64,
    nll_base: f64,
    nll_base2: f64,
    nll_nll_base: f64,
    p_diff: f64,
    p_diff2: f64,
    max_p_diff: f64,
    same_top: usize,
    count: usize,
}

fn mean_se(sum: f64, sum2: f64, n: usize) -> (f64, f64) {
    let m = sum / n as f64;
    let var = sum2 / n as f64 - m * m;
    (m, if var > 0.0 && n > 10 { (var / (n - 1) as f64).sqrt() } else { 0.0 })
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/kl.txt"));

/// The flags the usage block at the top of this file names, one a line (`examples/help-build.rs`)
const FLAGS: &str = include_str!(concat!(env!("OUT_DIR"), "/help/kl.flags"));

fn main() -> Result<()> {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    // a flag it does not take is refused, not passed over
    let taken = |arg: &String| !arg.starts_with("--") || FLAGS.lines().any(|flag| flag == arg);
    if let Some(other) = std::env::args().skip(1).find(|arg| !taken(arg)) {
        return Err(Error::new(format!("unknown argument {other}; see --help")));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.iter().position(|arg| arg == name).and_then(|at| args.get(at + 1)).cloned();
    let number = |name: &str| value(name).map(|text| text.parse::<usize>().expect("a number"));
    let dir = PathBuf::from(value("--model").expect("--model <directory>"));
    let piece = number("--piece").unwrap_or(512).max(1);

    let start = Instant::now();
    let Checkpoint { config, params, .. } = Checkpoint::open(&dir)?;
    let mut config = Config::from_json(&config)?;
    config.experts_trellis_dense = args.iter().any(|arg| arg == "--trellis-dense");
    let model =
        Model::load_mapped(&config, &params, &StoredArrays::from_dir(&dir)?, false, &TableOptions::default(), None)?;
    params.finish()?;
    model.eval()?;
    eprintln!("loaded {} in {:.1} s", dir.display(), start.elapsed().as_secs_f64());
    let reader = Reader { model: &model, piece };
    let vocab = config.vocab_size as usize;

    if let Some(path) = value("--write-base") {
        let tokens_path = value("--tokens").expect("--tokens <file>");
        let bytes = std::fs::read(&tokens_path).map_err(io(&tokens_path))?;
        let all: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let ctx = number("--ctx").unwrap_or(2048);
        let chunks = number("--chunks").unwrap_or(all.len() / ctx).min(all.len() / ctx);
        let header = Header { ctx, vocab, tokens: all[..chunks * ctx].to_vec() };
        let mut out = BufWriter::with_capacity(1 << 24, File::create(&path).map_err(io(&path))?);
        header.write(&mut out)?;
        let first = ctx / 2;
        let (mut nll, mut count) = (0f64, 0usize);
        for c in 0..chunks {
            let at = Instant::now();
            let tokens = &header.tokens[c * ctx..(c + 1) * ctx];
            reader.read(&tokens[..ctx - 1], first, |from, logits| {
                let (scales, mins, words) = pack(&logits, vocab)?;
                let mut row = vec![0u16; header.words()];
                for (r, (&scale, &min)) in scales.iter().zip(&mins).enumerate() {
                    row[0..2].copy_from_slice(&[(scale.to_bits() & 0xffff) as u16, (scale.to_bits() >> 16) as u16]);
                    row[2..4].copy_from_slice(&[(min.to_bits() & 0xffff) as u16, (min.to_bits() >> 16) as u16]);
                    row[4..4 + vocab].copy_from_slice(&words[r * vocab..(r + 1) * vocab]);
                    let bytes: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
                    out.write_all(&bytes).map_err(io(&path))?;
                    let next = tokens[from + r + 1] as usize;
                    nll -= (scale * words[r * vocab + next] as f32 + min) as f64;
                    count += 1;
                }
                Ok(())
            })?;
            eprintln!(
                "chunk {}/{chunks}: {:.1} s, reference perplexity so far {:.4}",
                c + 1,
                at.elapsed().as_secs_f64(),
                (nll / count as f64).exp()
            );
        }
        out.flush().map_err(io(&path))?;
        println!(
            "{}",
            json!({ "written": path, "ctx": ctx, "chunks": chunks, "rows": count, "perplexity": (nll / count as f64).exp() })
        );
        return Ok(());
    }

    let path = value("--base").expect("--write-base <file> or --base <file>");
    let mut input = BufReader::with_capacity(1 << 24, File::open(&path).map_err(io(&path))?);
    let header = Header::read(&mut input)?;
    if header.vocab != vocab {
        return Err(Error::new(format!("{path} has a vocabulary of {}, the model {vocab}", header.vocab)));
    }
    let (ctx, first) = (header.ctx, header.ctx / 2);
    let chunks = number("--chunks").unwrap_or(header.chunks()).min(header.chunks());
    let words = header.words();
    let mut sums = Sums::default();
    let mut chunk_means = Vec::new();
    let started = Instant::now();
    for c in 0..chunks {
        let at = Instant::now();
        let tokens = &header.tokens[c * ctx..(c + 1) * ctx];
        let before = sums.kld.len();
        reader.read(&tokens[..ctx - 1], first, |from, logits| {
            let rows = logits.shape()[0] as usize;
            let mut raw = vec![0u8; rows * words * 2];
            input.read_exact(&mut raw).map_err(io(&path))?;
            let row_words: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let (mut scales, mut mins, mut q) =
                (Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows * vocab));
            for r in 0..rows {
                let w = &row_words[r * words..(r + 1) * words];
                scales.push(f32::from_bits(w[0] as u32 | (w[1] as u32) << 16));
                mins.push(f32::from_bits(w[2] as u32 | (w[3] as u32) << 16));
                q.extend_from_slice(&w[4..4 + vocab]);
            }
            let scale = Array::from_f32(&scales, &[rows as i32, 1])?;
            let min = Array::from_f32(&mins, &[rows as i32, 1])?;
            let base =
                Array::from_slice(&q, &[rows as i32, vocab as i32])?.astype(Dtype::Float32)?.mul(&scale)?.add(&min)?;
            let logp = log_softmax(&logits, -1)?;
            let kept = base.gt(&Array::scalar(-16f32)?)?;
            let terms = base.exp()?.mul(&base.sub(&logp)?)?;
            let kld = where_(&kept, &terms, &Array::scalar(0f32)?)?.sum(Some(-1), false)?;
            let next: Vec<i32> = (0..rows).map(|r| tokens[from + r + 1] as i32).collect();
            let next = Array::from_i32(&next, &[rows as i32, 1])?;
            let nll = logp.take_along_axis(&next, -1)?.neg()?.reshape(&[-1])?;
            let nll_base = base.take_along_axis(&next, -1)?.neg()?.reshape(&[-1])?;
            let same = logits.argmax(Some(-1), false)?.eq(&base.argmax(Some(-1), false)?)?;
            eval_all(&[&kld, &nll, &nll_base, &same])?;
            let (kld, nll, nll_base, same) =
                (kld.to_vec_f32()?, nll.to_vec_f32()?, nll_base.to_vec_f32()?, same.to_vec::<bool>()?);
            for r in 0..rows {
                let (a, b) = (nll[r] as f64, nll_base[r] as f64);
                sums.nll += a;
                sums.nll2 += a * a;
                sums.nll_base += b;
                sums.nll_base2 += b * b;
                sums.nll_nll_base += a * b;
                let p_diff = (-a).exp() - (-b).exp();
                sums.p_diff += p_diff;
                sums.p_diff2 += p_diff * p_diff;
                sums.max_p_diff = sums.max_p_diff.max(p_diff.abs());
                sums.same_top += usize::from(same[r]);
                sums.count += 1;
            }
            sums.kld.extend(kld);
            Ok(())
        })?;
        let mean = sums.kld[before..].iter().map(|&k| k as f64).sum::<f64>() / (sums.kld.len() - before) as f64;
        chunk_means.push(mean);
        eprintln!("chunk {}/{chunks}: {:.1} s, mean divergence {mean:.5}", c + 1, at.elapsed().as_secs_f64());
    }
    let n = sums.count;
    let (kld_mean, kld_se) =
        mean_se(sums.kld.iter().map(|&k| k as f64).sum(), sums.kld.iter().map(|&k| (k as f64).powi(2)).sum(), n);
    let mut sorted = sums.kld.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize] as f64;
    let (nll, nll_se) = mean_se(sums.nll, sums.nll2, n);
    let (nll_base, _) = mean_se(sums.nll_base, sums.nll_base2, n);
    let (p_diff, _) = mean_se(sums.p_diff, sums.p_diff2, n);
    let summary = json!({
        "model": dir.display().to_string(),
        "base": path,
        "ctx": ctx,
        "chunks": chunks,
        "rows": n,
        "mean_kld": kld_mean,
        "mean_kld_se": kld_se,
        "median_kld": at(0.5),
        "p90_kld": at(0.9),
        "p99_kld": at(0.99),
        "p999_kld": at(0.999),
        "max_kld": at(1.0),
        "same_top": sums.same_top as f64 / n as f64,
        "ppl": nll.exp(),
        "ppl_se": nll.exp() * nll_se,
        "ppl_base": nll_base.exp(),
        "ln_ppl_ratio": nll - nll_base,
        "mean_p_diff": p_diff,
        "rms_p_diff": (sums.p_diff2 / n as f64).sqrt(),
        "max_p_diff": sums.max_p_diff,
        "chunk_mean_kld": chunk_means,
        "seconds": started.elapsed().as_secs_f64(),
    });
    println!("{summary}");
    if let Some(out) = value("--out") {
        std::fs::write(&out, serde_json::to_string_pretty(&summary).unwrap_or_default()).map_err(io(&out))?;
    }
    Ok(())
}
