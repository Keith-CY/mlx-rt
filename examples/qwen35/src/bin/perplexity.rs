//! Perplexity of a text read as the server reads a prompt, with the keys and values of the
//! attention layers kept plain or packed as `examples/serve`'s `--kv-bits` keeps them
//! ([`qwen35::score`]).
//!
//! ```text
//! perplexity <model directory> --tokens <file> [--window 2048] [--piece 512] [--limit N]
//!            [--kv plain,8,4,8/4] [--group-size 64] [--out <file.jsonl>] [--losses <prefix>]
//! ```
//!
//! - `--tokens`: the text's token ids, little-endian uint32, as `tools/perplexity_text.py` writes
//!   them with the model's tokenizer.
//! - The first `--limit` tokens (all by default) are cut into windows of `--window` tokens, one
//!   after the other; what is left after the last whole window is not read. Each window starts
//!   from an empty cache and scores its tokens after the first, `window - 1` of them, in pieces of
//!   `--piece` tokens, one step each.
//! - `--kv`: the settings, all read over each window, taking turns piece by piece; the first is
//!   the reference of the divergence and of the agreement of the most likely token. `plain`;
//!   `8` or `4` (`--kv-bits`); `8/4` (`--key-bits 8 --kv-bits 4`); with `:g32`, `:g64` or
//!   `:g128` after one for a group size other than `--group-size`'s.
//! - `--out`: a line of JSON per window and setting, then one per setting over all the windows,
//!   which is also printed. `--losses <prefix>`: every scored token's loss per setting in
//!   `<prefix>-<setting>.f32` (little-endian float32, in the order of the text), and for the
//!   settings after the first its divergence in `<prefix>-<setting>.kl.f32`, to compare with
//!   another program's (`tools/perplexity_mlx_lm.py` writes the same).
use std::io::Write;
use std::path::{Path, PathBuf};

use mlx_rt::serve::BatchModel;
use mlx_rt::{weights_fingerprint, Error, Quantization, Result};
use qwen35::model::Model;
use qwen35::score::{score_window, Scored, Setting};
use qwen35::served::Served;
use serde_json::{json, Value};

struct Args {
    dir: PathBuf,
    tokens: PathBuf,
    window: usize,
    piece: usize,
    limit: Option<usize>,
    settings: Vec<Setting>,
    out: Option<PathBuf>,
    losses: Option<String>,
}

fn args() -> Result<Args> {
    let mut argv = std::env::args().skip(1);
    let usage = "usage: perplexity <model directory> --tokens <file> [--window N] [--piece N] [--limit N] \
                 [--kv plain,8,4,8/4] [--group-size N] [--out <file>] [--losses <prefix>]";
    let dir = PathBuf::from(argv.next().ok_or_else(|| Error::new(usage))?);
    let (mut tokens, mut window, mut piece, mut limit, mut kv, mut group, mut out, mut losses) =
        (None, 2048, 512, None, "plain,8,4,8/4".to_string(), 64, None, None);
    while let Some(flag) = argv.next() {
        let mut value = || argv.next().ok_or_else(|| Error::new(format!("{flag} needs a value")));
        let number = |text: String| text.parse::<usize>().map_err(|_| Error::new(format!("{flag} takes a number")));
        match flag.as_str() {
            "--tokens" => tokens = Some(PathBuf::from(value()?)),
            "--window" => window = number(value()?)?,
            "--piece" => piece = number(value()?)?,
            "--limit" => limit = Some(number(value()?)?),
            "--kv" => kv = value()?,
            "--group-size" => group = number(value()?)? as i32,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--losses" => losses = Some(value()?),
            _ => return Err(Error::new(format!("unknown argument {flag}; {usage}"))),
        }
    }
    let settings = kv.split(',').map(|s| Setting::parse(s.trim(), group)).collect::<Result<Vec<_>>>()?;
    let tokens = tokens.ok_or_else(|| Error::new(usage))?;
    if window < 2 || piece == 0 {
        return Err(Error::new("--window is at least 2 and --piece at least 1"));
    }
    Ok(Args { dir, tokens, window, piece, limit, settings, out, losses })
}

fn read_tokens(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    if bytes.len() % 4 != 0 {
        return Err(Error::new(format!("{}: not a whole number of uint32", path.display())));
    }
    Ok(bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn scheme(q: Option<Quantization>) -> Value {
    match q {
        None => json!("plain"),
        Some(Quantization::Affine { group_size, bits }) => json!({ "bits": bits, "group_size": group_size }),
        Some(other) => json!(format!("{other:?}")),
    }
}

/// Everything one setting gave, over all the windows.
#[derive(Default)]
struct Total {
    losses: Vec<f32>,
    divergence: Vec<f32>,
    same_top: usize,
    seconds: f64,
}

fn mean(values: impl Iterator<Item = f64>) -> (f64, f64, usize) {
    // the mean, the standard deviation (n - 1) and the count
    let values: Vec<f64> = values.collect();
    let n = values.len();
    let m = values.iter().sum::<f64>() / n as f64;
    let var = values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n.max(2) - 1) as f64;
    (m, var.sqrt(), n)
}

fn summary(setting: &Setting, total: &Total, first: Option<&Total>, args: &Args, windows: usize) -> Value {
    let (loss, sd, n) = mean(total.losses.iter().map(|&l| l as f64));
    let ppl = loss.exp();
    let mut out = json!({
        "summary": true,
        "setting": setting.name,
        "keys": scheme(setting.keys),
        "values": scheme(setting.values),
        "window": args.window,
        "piece": args.piece,
        "windows": windows,
        "scored": n,
        "mean_loss": loss,
        "perplexity": ppl,
        // the standard error of the mean loss, carried to the perplexity as mlx-lm's script does
        "perplexity_se": ppl * sd / (n as f64).sqrt(),
        "seconds": total.seconds,
        "tokens_per_second": n as f64 / total.seconds,
    });
    if let Some(first) = first {
        let (delta, delta_sd, _) = mean(total.losses.iter().zip(&first.losses).map(|(&a, &b)| a as f64 - b as f64));
        let (kl, _, _) = mean(total.divergence.iter().map(|&d| d as f64));
        let mut sorted = total.divergence.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize] as f64;
        let first_ppl = mean(first.losses.iter().map(|&l| l as f64)).0.exp();
        let extra = json!({
            "delta_mean_loss": delta,
            // the standard error of the mean of the token-by-token differences
            "delta_mean_loss_se": delta_sd / (n as f64).sqrt(),
            "delta_perplexity": ppl - first_ppl,
            "delta_perplexity_percent": 100.0 * (ppl / first_ppl - 1.0),
            "mean_kl": kl,
            "median_kl": at(0.5),
            "p99_kl": at(0.99),
            "max_kl": at(1.0),
            "same_top": total.same_top as f64 / n as f64,
        });
        if let (Value::Object(out), Value::Object(extra)) = (&mut out, extra) {
            out.extend(extra);
        }
    }
    out
}

fn run() -> Result<()> {
    let args = args()?;
    let mut tokens = read_tokens(&args.tokens)?;
    if let Some(limit) = args.limit {
        tokens.truncate(limit);
    }
    let windows = tokens.len() / args.window;
    if windows == 0 {
        return Err(Error::new(format!("{} tokens, fewer than one window of {}", tokens.len(), args.window)));
    }
    let model = Model::from_dir(&args.dir)?;
    // the layers as the batcher sees them: keys and values in the embedding's element type
    let served = Served::new(model, weights_fingerprint(&args.dir)?)?;
    let layers = served.layers();
    let model = &served.model;
    let mut out = match &args.out {
        Some(path) => Some(std::fs::File::create(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?),
        None => None,
    };
    let mut emit = |line: Value| -> Result<()> {
        if let Some(file) = out.as_mut() {
            writeln!(file, "{line}").map_err(|e| Error::new(format!("writing the results: {e}")))?;
        }
        Ok(())
    };
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    emit(json!({
        "program": "mlx-rt perplexity",
        "model": name(&args.dir),
        "tokens_file": name(&args.tokens),
        "tokens": tokens.len(),
        "window": args.window,
        "piece": args.piece,
        "windows": windows,
        "block_size": mlx_rt::serve::BatcherOptions::default().block_size,
        "settings": args.settings.iter().map(|s| s.name.clone()).collect::<Vec<_>>(),
    }))?;
    let mut totals: Vec<Total> = args.settings.iter().map(|_| Total::default()).collect();
    for w in 0..windows {
        let start = w * args.window;
        let scored: Vec<Scored> =
            score_window(model, &layers, &tokens[start..start + args.window], args.piece, &args.settings)?;
        for ((setting, s), total) in args.settings.iter().zip(&scored).zip(totals.iter_mut()) {
            let same = s.same_top.iter().filter(|&&b| b).count();
            emit(json!({
                "window": w,
                "first_token": start,
                "scored": s.losses.len(),
                "setting": setting.name,
                "loss_sum": s.losses.iter().map(|&l| l as f64).sum::<f64>(),
                "kl_sum": match s.divergence.is_empty() {
                    true => Value::Null,
                    false => json!(s.divergence.iter().map(|&d| d as f64).sum::<f64>()),
                },
                "same_top": match s.same_top.is_empty() { true => Value::Null, false => json!(same) },
                "seconds": s.seconds,
            }))?;
            total.losses.extend(&s.losses);
            total.divergence.extend(&s.divergence);
            total.same_top += same;
            total.seconds += s.seconds;
        }
        let first = &totals[0];
        eprintln!(
            "window {}/{windows}: {} tokens, plain perplexity so far {:.4}",
            w + 1,
            first.losses.len(),
            mean(first.losses.iter().map(|&l| l as f64)).0.exp()
        );
    }
    for (i, (setting, total)) in args.settings.iter().zip(&totals).enumerate() {
        let first = if i > 0 { Some(&totals[0]) } else { None };
        let line = summary(setting, total, first, &args, windows);
        println!("{line}");
        emit(line)?;
        if let Some(prefix) = &args.losses {
            for (kind, values) in [("", &total.losses), (".kl", &total.divergence)] {
                if values.is_empty() {
                    continue;
                }
                let path = format!("{prefix}-{}{kind}.f32", setting.name);
                let bytes: Vec<u8> = values.iter().flat_map(|l| l.to_le_bytes()).collect();
                std::fs::write(&path, bytes).map_err(|e| Error::new(format!("{path}: {e}")))?;
            }
        }
    }
    Ok(())
}

/// What `--help` prints: the comment at the top of this file (`examples/help-build.rs`)
const HELP: &str = include_str!(concat!(env!("OUT_DIR"), "/help/perplexity.txt"));

fn main() -> std::process::ExitCode {
    if std::env::args().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{HELP}");
        return std::process::ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("perplexity: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
