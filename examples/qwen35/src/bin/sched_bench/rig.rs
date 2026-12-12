//! What every measurement uses: the output, the model on its worker, the prompts, and the steps of
//! a prefill and of a decode loop written out so that each can be timed.
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mlx_rt::{
    async_eval, eval_all, load_safetensors, memory, Array, Dtype, Error, Owned, Parameters, Params, QuantizationConfig,
    Result, Worker, WorkerOptions,
};
use qwen35::chat::{chat_prompt, Vocabulary};
use qwen35::model::{token_ids, Cache, Config, Model};
use serde_json::{json, Value};

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

static OUTPUT: OnceLock<Mutex<Box<dyn Write + Send>>> = OnceLock::new();

/// Where the records go: a file that is appended to, or the standard output.
pub fn open_output(path: Option<&Path>) -> std::result::Result<(), Failure> {
    let out: Box<dyn Write + Send> = match path {
        Some(path) => Box::new(OpenOptions::new().create(true).append(true).open(path)?),
        None => Box::new(std::io::stdout()),
    };
    OUTPUT.set(Mutex::new(out)).map_err(|_| "the output was opened twice")?;
    Ok(())
}

/// Writes one record as a line of JSON, at once: a run that is stopped keeps what it measured,
/// and the child processes of the sweep append to the same file.
pub fn emit(record: Value) {
    let mut out = OUTPUT.get().expect("the output is opened first").lock().unwrap();
    let _ = writeln!(out, "{record}");
    let _ = out.flush();
}

/// Milliseconds since `start`.
pub fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// Three decimals: a microsecond when the unit is a millisecond.
pub fn round(value: f64) -> f64 {
    (value * 1e3).round() / 1e3
}

pub fn rounded(values: &[f64]) -> Vec<f64> {
    values.iter().map(|&value| round(value)).collect()
}

/// Count, mean, median, 95th percentile, smallest and largest of `samples`.
pub fn stats(samples: &[f64]) -> Value {
    if samples.is_empty() {
        return json!({ "n": 0 });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| sorted[((sorted.len() - 1) as f64 * share).round() as usize];
    json!({
        "n": sorted.len(),
        "mean": round(sorted.iter().sum::<f64>() / sorted.len() as f64),
        "median": round(at(0.5)),
        "p95": round(at(0.95)),
        "min": round(sorted[0]),
        "max": round(sorted[sorted.len() - 1]),
    })
}

/// The system's load averages over 1, 5 and 15 minutes.
pub fn load_averages() -> Vec<f64> {
    extern "C" {
        fn getloadavg(averages: *mut f64, count: i32) -> i32;
    }
    let mut averages = [0f64; 3];
    let got = unsafe { getloadavg(averages.as_mut_ptr(), 3) };
    averages[..got.max(0) as usize].iter().map(|&value| (value * 100.0).round() / 100.0).collect()
}

/// A small generator of repeatable numbers (xorshift), for the prompt's words and the arrival
/// times.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Random {
        Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// In `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Which model the measurements run on.
#[derive(Clone)]
pub enum Source {
    /// A model directory, a local copy of `mlx-community/Qwen3.5-9B-4bit`
    Dir(PathBuf),
    /// One safetensors file with the configuration in its metadata, as mlx-rt-models'
    /// `tools/qwen35/layer_reference.py` writes it: the four-layer model of the tests, to try the
    /// harness without the checkpoint
    Tiny(PathBuf),
}

impl Source {
    fn load(&self) -> Result<Model> {
        match self {
            Source::Dir(dir) => Model::from_dir(dir),
            Source::Tiny(file) => {
                let (mut arrays, mut metadata) = load_safetensors(file)?;
                arrays.retain(|name, _| !name.starts_with("ref."));
                let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
                let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
                let model = Model::new(&Config::from_json(&config)?, &params)?;
                params.finish()?;
                model.eval()?;
                Ok(model)
            }
        }
    }

    /// A name for the records: the last part of the path.
    pub fn name(&self) -> String {
        let (Source::Dir(path) | Source::Tiny(path)) = self;
        path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

/// A model on a worker of its own.
pub struct Loaded {
    pub model: Owned<Model>,
    pub config: Config,
    pub worker: Worker,
}

impl Loaded {
    /// Starts the worker `name`, loads the model on it and runs a short prompt and a few steps,
    /// so that the kernels are compiled before anything is timed.
    pub fn new(name: &str, source: &Source, warm_up: &[i32]) -> std::result::Result<Loaded, Failure> {
        Loaded::with_options(name, source, warm_up, WorkerOptions::new())
    }

    /// [`Loaded::new`] on a worker with `options`, such as a gate.
    pub fn with_options(
        name: &str,
        source: &Source,
        warm_up: &[i32],
        options: WorkerOptions,
    ) -> std::result::Result<Loaded, Failure> {
        let worker = Worker::spawn_with(name, options)?;
        if matches!(source, Source::Dir(_)) {
            // as the example's engine does: the weights stay resident between steps
            worker.run(|| memory::set_wired_limit(memory::recommended_working_set()?))?;
        }
        let from = source.clone();
        let model = worker.own(move || from.load())?;
        let config = worker.run_with(&model, |model| Ok(model.config.clone()))?;
        let loaded = Loaded { model, config, worker };
        let (config, tokens) = (loaded.config.clone(), warm_up.to_vec());
        loaded.worker.run_with(&loaded.model, move |model| {
            let half = tokens.len() / 2;
            let mut cache = Cache::new(&config);
            read(model, &mut cache, &tokens[..half], false, None)?;
            read(model, &mut cache, &tokens[half..], false, Some(&mut Vec::new()))?;
            let mut talk = Talk::start(model, &config, &tokens[..half])?;
            for _ in 0..4 {
                talk.next_ahead(model)?;
                talk.next_sync(model, None)?;
                talk.next_sync(model, Some(&mut Vec::new()))?;
            }
            Ok(())
        })?;
        Ok(loaded)
    }
}

/// The token ids the measurements read.
pub struct Prompts {
    /// The long prompt of the background work
    pub long: Arc<Vec<i32>>,
    /// The short prompt of an interactive request
    pub short: Arc<Vec<i32>>,
}

impl Prompts {
    /// For a model directory: `long_tokens` tokens of made-up English, and a one-line question in
    /// the chat format. For the small test model, which has no tokenizer: random ids.
    pub fn new(
        source: &Source,
        vocab_size: i32,
        long_tokens: usize,
        seed: u64,
    ) -> std::result::Result<Prompts, Failure> {
        let mut random = Random::new(seed);
        match source {
            Source::Dir(dir) => {
                let vocabulary = Vocabulary::from_dir(dir)?;
                let mut words = long_tokens + long_tokens / 4 + 16;
                let long = loop {
                    let ids = vocabulary.encode(&made_up_text(&mut random, words))?;
                    if ids.len() >= long_tokens {
                        break ids[..long_tokens].to_vec();
                    }
                    words *= 2;
                };
                let short = vocabulary.encode(&chat_prompt("Why is the sky blue?"))?;
                Ok(Prompts { long: Arc::new(long), short: Arc::new(short) })
            }
            Source::Tiny(_) => {
                let mut ids = |count: usize| (0..count).map(|_| (random.next() % vocab_size as u64) as i32).collect();
                Ok(Prompts { long: Arc::new(ids(long_tokens)), short: Arc::new(ids(8)) })
            }
        }
    }
}

/// Sentences of common words: the timing of a forward pass does not depend on what the text says.
fn made_up_text(random: &mut Random, words: usize) -> String {
    const WORDS: [&str; 48] = [
        "the",
        "river",
        "report",
        "said",
        "that",
        "a",
        "small",
        "group",
        "of",
        "people",
        "walked",
        "to",
        "market",
        "before",
        "noon",
        "and",
        "counted",
        "every",
        "boat",
        "on",
        "water",
        "while",
        "wind",
        "from",
        "north",
        "carried",
        "smell",
        "rain",
        "over",
        "old",
        "bridge",
        "where",
        "children",
        "were",
        "waiting",
        "for",
        "their",
        "teacher",
        "who",
        "had",
        "promised",
        "story",
        "about",
        "seven",
        "mountains",
        "in",
        "winter",
        "light",
    ];
    let mut text = String::new();
    let mut in_sentence = 0;
    for _ in 0..words {
        let word = WORDS[(random.next() % WORDS.len() as u64) as usize];
        if in_sentence > 0 {
            text.push(' ');
        }
        text.push_str(word);
        in_sentence += 1;
        if in_sentence > 6 && random.next() % 6 == 0 {
            text.push_str(".\n");
            in_sentence = 0;
        }
    }
    text
}

/// The pieces a prompt is read in: `size` tokens at a time, or all at once for `size` 0.
pub fn pieces(tokens: &[i32], size: usize) -> Vec<&[i32]> {
    match size {
        0 => vec![tokens],
        size => tokens.chunks(size).collect(),
    }
}

/// What the last piece of a prompt, or a decode step, ends with.
pub struct Picked {
    /// The token with the highest score, `[1, 1]`
    pub choice: Array,
    /// The scores of every token, `[1, vocabulary]`
    pub logits: Array,
}

impl Picked {
    pub fn token(&self) -> Result<i32> {
        Ok(self.choice.item::<u32>()? as i32)
    }

    /// The scores as numbers, to compare two runs bit for bit.
    pub fn scores(&self) -> Result<Vec<f32>> {
        self.logits.astype(Dtype::Float32)?.to_vec_f32()
    }
}

/// A short name for a list of scores: equal lists have equal names.
pub fn fingerprint(scores: &[f32]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for score in scores {
        for byte in score.to_bits().to_le_bytes() {
            hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// Runs the tokens `ids`, `[1, length]`, through the model and evaluates the result: the cache
/// alone when more of the prompt follows, as mlx-lm's prefill loop does, and the cache, the
/// scores and the token picked when `last`.
///
/// With `layers`, the pass is evaluated at every layer boundary instead of once at its end, and
/// the time each layer took is appended there, in milliseconds. (That variant also computes the
/// last layer's MLP of a piece that is not the last, which the single evaluation leaves out
/// because nothing the cache keeps depends on it.)
fn forward(
    model: &Model,
    cache: &mut Cache,
    ids: &Array,
    last: bool,
    layers: Option<&mut Vec<f64>>,
) -> Result<Option<Picked>> {
    let hidden = match layers {
        None => model.hidden(ids, cache, None)?,
        Some(times) => {
            let mut mark = Instant::now();
            let mut boundary = |_: usize, built: &[&Array]| {
                eval_all(built)?;
                times.push(ms(mark));
                mark = Instant::now();
                Ok(())
            };
            model.hidden_with_boundaries(ids, cache, None, Some(&mut boundary))?
        }
    };
    if !last {
        eval_all(&cache.arrays())?;
        return Ok(None);
    }
    let logits = model.logits(&hidden.at(1, -1)?)?;
    let choice = logits.argmax(Some(-1), true)?;
    let mut outputs = cache.arrays();
    outputs.extend([&choice, &logits]);
    eval_all(&outputs)?;
    Ok(Some(Picked { choice, logits }))
}

/// [`forward`] for one piece of a prompt.
pub fn read(
    model: &Model,
    cache: &mut Cache,
    tokens: &[i32],
    last: bool,
    layers: Option<&mut Vec<f64>>,
) -> Result<Option<Picked>> {
    forward(model, cache, &token_ids(tokens)?, last, layers)
}

/// Reads a whole prompt into `cache`, `size` tokens at a time, and returns the time of every
/// piece in milliseconds and what the last one picked.
pub fn prefill(model: &Model, cache: &mut Cache, tokens: &[i32], size: usize) -> Result<(Vec<f64>, Picked)> {
    let parts = pieces(tokens, size);
    let mut times = Vec::with_capacity(parts.len());
    let mut picked = None;
    for (index, part) in parts.iter().enumerate() {
        let start = Instant::now();
        picked = read(model, cache, part, index + 1 == parts.len(), None)?;
        times.push(ms(start));
    }
    Ok((times, picked.ok_or_else(|| Error::new("the prompt is empty"))?))
}

/// A conversation that is being decoded: its cache and the token picked last.
pub struct Talk {
    pub cache: Cache,
    /// The token picked last, `[1, 1]`. After [`Talk::next_ahead`] it is the output of a step that
    /// may still be running, and the cache is one step past it.
    pending: Array,
}

impl Talk {
    /// Reads `prompt` into a new cache in one pass.
    pub fn start(model: &Model, config: &Config, prompt: &[i32]) -> Result<Talk> {
        let mut cache = Cache::new(config);
        let picked = read(model, &mut cache, prompt, true, None)?.ok_or_else(|| Error::new("no token was picked"))?;
        Ok(Talk { cache, pending: picked.choice })
    }

    /// Carries on from a prompt that was read piece by piece: its cache and what its last piece
    /// picked.
    pub fn resume(cache: Cache, picked: Picked) -> Talk {
        Talk { cache, pending: picked.choice }
    }

    /// One token the way the example's engine decodes: the step that reads the pending token is
    /// built and started first, then the pending token is read. Returns once the step that was
    /// under way is done; the one just started carries on.
    pub fn next_ahead(&mut self, model: &Model) -> Result<i32> {
        let following = model.next_logits(&self.pending, &mut self.cache)?.argmax(Some(-1), true)?;
        let mut outputs = self.cache.arrays();
        outputs.push(&following);
        async_eval(&outputs)?;
        let token = self.pending.item::<u32>()? as i32;
        self.pending = following;
        Ok(token)
    }

    /// One token with nothing left running: the step that reads the pending token is built,
    /// evaluated and waited for. With `layers`, evaluated at every layer boundary; see [`read`].
    pub fn next_sync(&mut self, model: &Model, layers: Option<&mut Vec<f64>>) -> Result<i32> {
        let picked = forward(model, &mut self.cache, &self.pending, true, layers)?
            .ok_or_else(|| Error::new("no token was picked"))?;
        let token = picked.token()?;
        self.pending = picked.choice;
        Ok(token)
    }

    /// Waits for the step [`Talk::next_ahead`] left running.
    pub fn drain(&self) -> Result<()> {
        let mut running = self.cache.arrays();
        running.push(&self.pending);
        eval_all(&running)
    }
}

impl Drop for Talk {
    fn drop(&mut self) {
        // the step under way finishes before the next measurement starts
        let _ = self.drain();
    }
}
