//! Loads the small Qwen3.5 model of the repository (four layers, random weights, quantized like
//! the real checkpoint) and runs one forward pass, then prints where the shader library came
//! from. It exists to be measured: built with the `size` profile (`lto = "fat"`, one codegen
//! unit, stripped, `panic = "abort"`), it is what an engine on this library costs before the
//! engine's own code. CI checks that it links nothing outside the system and runs alone in an
//! empty directory, and records its size against `size-budget.toml`.
//!
//! ```sh
//! cargo build --profile size -p size
//! target/size/size [crates/mlx-rt-models/tests/qwen35/reference/tiny_bf16.safetensors]
//! ```
use std::process::ExitCode;

use mlx_rt::{load_safetensors, metal, Error, Params, QuantizationConfig, Result};
use mlx_rt_models::qwen35::model::{token_ids, Cache, Config, Model};

const DEFAULT: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/tiny_bf16.safetensors");

fn run(path: &str) -> Result<()> {
    let start = std::time::Instant::now();
    let (mut arrays, mut metadata) = load_safetensors(path)?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    let mut cache = Cache::new(&model.config);
    let logits = model.next_logits(&token_ids(&[1, 2, 3, 4, 5, 6, 7, 8])?, &mut cache)?;
    let token = logits.argmax(Some(-1), false)?.item::<u32>()?;
    // from the start of the program to the first token: loading, the shader library, and the
    // kernels compiled at first use (none the second time on the same machine, if Metal's cache
    // keeps them)
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    let origin = metal::library_origin()?.unwrap_or_default();
    println!(
        "next token {token} after {elapsed:.1} ms; shader library from {origin} ({} bytes embedded)",
        metal::embedded_size()
    );
    Ok(())
}

fn main() -> ExitCode {
    let path = std::env::args().nth(1).unwrap_or_else(|| DEFAULT.to_string());
    match run(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{path}: {error}");
            ExitCode::FAILURE
        }
    }
}
