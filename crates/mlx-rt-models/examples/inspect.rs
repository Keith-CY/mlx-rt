//! What a checkpoint's weight files hold and what loading them takes, told from their headers:
//! the quantization `config.json` declares, the arrays by element type, and the load estimate
//! of the checkpoint's architecture ([`mlx_rt_models::estimate`]). With `--load` the model is
//! then loaded and what it holds is measured beside the estimate.
//!
//! ```sh
//! cargo run --release -p mlx-rt-models --example inspect -- <checkpoint> [--arrays] [--load]
//!       [--mtp] [--text-only] [--table-cache-rows <rows>] [--experts-dir <directory> [--experts-gb <GB>]]
//!       [--embedding-in-files] [--draft-model <directory>] [--towers none|vision|all] [--speech]
//! ```
//!
//! `--arrays` lists every array: name, element type, shape, bytes, file. The Qwen4 options are
//! those of `qwen4::Options`; `--towers` says which towers of an EmbeddingGemma 2 checkpoint
//! are built (`vision` by default), and `--speech` has a Qwen3-ASR checkpoint opened with its
//! audio tower, where the registry's loader builds the decoder alone.
//!
//! With `--load`, after the model is loaded and evaluated: the bytes of its buffers as the
//! loader counts them, what MLX's allocator holds for live arrays, and how much the process's
//! footprint grew. The first two are compared with the estimate's bytes in memory.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use mlx_rt::memory;
use mlx_rt::serve::BatchModel;
use mlx_rt_models::embedding_gemma2::{self, Towers};
use mlx_rt_models::{qwen3_asr, qwen4, CheckpointFiles, LoadEstimate, LoadOptions, Registry};

struct Options {
    path: PathBuf,
    arrays: bool,
    load: bool,
    qwen4: qwen4::Options,
    towers: Towers,
    speech: bool,
}

fn options() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Options {
        path: PathBuf::new(),
        arrays: false,
        load: false,
        qwen4: qwen4::Options::new(),
        towers: Towers::default(),
        speech: false,
    };
    let (mut experts_dir, mut experts_gb) = (None, None);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} takes a value"));
        match flag.as_str() {
            "--arrays" => parsed.arrays = true,
            "--load" => parsed.load = true,
            "--mtp" => parsed.qwen4.mtp = true,
            "--text-only" => parsed.qwen4.text_only = true,
            "--embedding-in-files" => parsed.qwen4.embedding_in_files = true,
            "--speech" => parsed.speech = true,
            "--table-cache-rows" => {
                parsed.qwen4.table.cache_rows = value()?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--experts-dir" => experts_dir = Some(PathBuf::from(value()?)),
            "--experts-gb" => experts_gb = Some(value()?.parse::<f64>().map_err(|e| format!("{flag}: {e}"))?),
            "--draft-model" => parsed.qwen4.draft = Some(PathBuf::from(value()?)),
            "--towers" => {
                parsed.towers = match value()?.as_str() {
                    "none" => Towers::NONE,
                    "vision" => Towers::default(),
                    "all" => Towers::ALL,
                    other => return Err(format!("--towers none|vision|all, not {other}")),
                }
            }
            path if !path.starts_with("--") && parsed.path.as_os_str().is_empty() => parsed.path = PathBuf::from(path),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if parsed.path.as_os_str().is_empty() {
        return Err(String::from("usage: inspect <checkpoint> [--arrays] [--load] [options]"));
    }
    parsed.qwen4.experts = experts_dir.map(|dir| qwen4::ExpertFiles {
        dir,
        limit: experts_gb.map_or(u64::MAX, |gb| (gb * (1u64 << 30) as f64) as u64),
    });
    Ok(parsed)
}

/// The `quantization` of a configuration in a line.
fn quantization(config: &serde_json::Value) -> String {
    let Some(table) = config.get("quantization").and_then(serde_json::Value::as_object) else {
        return String::from("quantization: none declared");
    };
    let number = |key: &str| table.get(key).map_or(String::from("the mode's"), |value| value.to_string());
    let mode = table.get("mode").and_then(serde_json::Value::as_str).unwrap_or("affine");
    let layers = table.values().filter(|value| value.is_object()).count();
    format!(
        "quantization: {mode}, {} bits in groups of {}; {layers} layers with an entry of their own",
        number("bits"),
        number("group_size")
    )
}

/// The footprint of the process, as the system's memory tools report it.
fn footprint() -> u64 {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    // rusage_info_v0: a 16-byte identifier, then 64-bit counters, the footprint the eighth
    let mut info = [0u64; 12];
    // SAFETY: flavor 0 writes 96 bytes, which the buffer has
    match unsafe { proc_pid_rusage(getpid(), 0, info.as_mut_ptr()) } {
        0 => info[9],
        _ => 0,
    }
}

/// A registry whose Qwen4 loader and estimator take `options`.
fn registry(options: &qwen4::Options) -> Registry {
    let mut registry = Registry::builtin();
    for model_type in qwen4::MODEL_TYPES {
        let (load, estimate) = (options.clone(), options.clone());
        registry.register(*model_type, move |checkpoint, o: &LoadOptions| qwen4::load_with(checkpoint, o, &load));
        registry.register_estimator(*model_type, move |files, o| qwen4::estimate_with(files, o, &estimate));
    }
    registry
}

fn estimate(files: &CheckpointFiles, options: &Options) -> Result<LoadEstimate, mlx_rt_models::CheckError> {
    let encoder = embedding_gemma2::MODEL_TYPES.contains(&files.model_type.as_str());
    let hears = qwen3_asr::MODEL_TYPES.contains(&files.model_type.as_str());
    match (encoder, hears && options.speech) {
        (true, _) => embedding_gemma2::estimate_with(files, options.towers),
        (_, true) => qwen3_asr::estimate_speech(files),
        _ => registry(&options.qwen4).estimate_files(files, &LoadOptions::default()),
    }
}

/// Loads the checkpoint as the estimate assumed and returns the bytes of the buffers of what
/// was loaded, which is kept until the process ends.
fn load(files: &CheckpointFiles, options: &Options) -> mlx_rt::Result<usize> {
    let encoder = embedding_gemma2::MODEL_TYPES.contains(&files.model_type.as_str());
    let hears = qwen3_asr::MODEL_TYPES.contains(&files.model_type.as_str());
    Ok(match (encoder, hears && options.speech) {
        (true, _) => {
            let model = embedding_gemma2::Model::open_with(&files.path, options.towers)?;
            let bytes = memory::held(&model)?;
            std::mem::forget(model);
            bytes
        }
        (_, true) => {
            let speech = qwen3_asr::open(&files.path)?;
            let bytes = speech.decoder.weight_bytes();
            std::mem::forget(speech);
            bytes
        }
        _ => {
            let loaded = registry(&options.qwen4).load(&files.path, &LoadOptions::default())?;
            let bytes = loaded.model.weight_bytes();
            std::mem::forget(loaded);
            bytes
        }
    })
}

fn run() -> Result<(), String> {
    let options = options()?;
    let files = CheckpointFiles::open(&options.path).map_err(|e| e.to_string())?;
    let config: serde_json::Value = serde_json::from_str(&files.config).map_err(|e| e.to_string())?;
    println!("{}", quantization(&config));
    let mut by_type: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    for array in &files.arrays {
        let entry = by_type.entry(array.dtype.safetensors_name().unwrap_or("?")).or_default();
        *entry = (entry.0 + 1, entry.1 + array.bytes);
    }
    let counts: Vec<String> =
        by_type.iter().map(|(name, (arrays, bytes))| format!("{name} {arrays} ({bytes} bytes)")).collect();
    println!("{} arrays: {}", files.arrays.len(), counts.join(", "));
    if options.arrays {
        for array in &files.arrays {
            let file = array.file.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
            println!("{}\t{:?}\t{:?}\t{}\t{file}", array.name, array.dtype, array.shape, array.bytes);
        }
    }
    let estimate = estimate(&files, &options).map_err(|e| e.to_string())?;
    println!("{estimate}");
    println!(
        "estimate: resident {} bytes, in files {} bytes (kept at most {}), unread {} bytes",
        estimate.resident_bytes(),
        estimate.in_files_bytes(),
        estimate.kept_bytes(),
        estimate.unread_bytes()
    );
    if !options.load {
        return Ok(());
    }
    let failed = |e: mlx_rt::Error| e.to_string();
    let before = (memory::active().map_err(failed)?, footprint());
    let buffers = load(&files, &options).map_err(failed)?;
    mlx_rt::synchronize().map_err(failed)?;
    let active = memory::active().map_err(failed)? - before.0;
    let cache = memory::cache().map_err(failed)?;
    let grown = footprint().saturating_sub(before.1);
    let off = |measured: u64| 100.0 * (estimate.resident_bytes() as f64 - measured as f64) / measured.max(1) as f64;
    println!(
        "loaded: buffers {buffers} bytes (estimate {:+.3} %), MLX active {active} bytes (estimate {:+.3} %), \
         MLX cache {cache} bytes, footprint grew {grown} bytes (estimate {:+.3} %)",
        off(buffers as u64),
        off(active as u64),
        off(grown)
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inspect: {error}");
            ExitCode::FAILURE
        }
    }
}
