//! The model on its own thread.
//!
//! Arrays stay on the thread that made them, so the model and every conversation's cache live on
//! a [`Worker`] and the rest of the program holds handles. What crosses between the threads is
//! plain data: token ids in, a token id and numbers out.
//!
//! Decoding runs one step ahead. When a token is asked for, the step that takes it as its input
//! is built and started first, on the token as an array whose value is still being computed, and
//! only then is the token read. The GPU works on one step while the CPU prepares the next, the
//! way mlx-lm's generation loop does it.
use std::path::{Path, PathBuf};

use mlx_rt::{async_eval, eval_all, memory, Array, Dtype, Error, Owned, Parameters, Result, Worker};

use crate::model::{token_ids, Cache, Config, Model};

/// A loaded model, usable from any thread.
pub struct Engine {
    worker: Worker,
    model: Owned<Model>,
    config: Config,
    /// The process's wired limit before this engine raised it
    wired_before: usize,
}

/// The model's memory of one conversation.
pub struct Session {
    state: Owned<Conversation>,
}

/// What a session keeps on the worker.
struct Conversation {
    cache: Cache,
    /// The token picked by the step under way, `[1, 1]`; the cache is already one step past it
    ahead: Option<Array>,
}

impl Drop for Conversation {
    fn drop(&mut self) {
        // let the step under way finish before anything else changes on this thread
        let mut running = self.cache.arrays();
        running.extend(&self.ahead);
        let _ = eval_all(&running);
    }
}

/// What came out of reading a prompt.
pub struct First {
    /// The token with the highest score to come next
    pub token: i32,
    /// The score of every token of the vocabulary, when asked for
    pub logits: Option<Vec<f32>>,
}

/// Builds the step that reads `ids` and starts it without waiting. Returns the token it picks,
/// `[1, 1]`, not yet computed.
fn begin(model: &Model, cache: &mut Cache, ids: &Array) -> Result<Array> {
    let choice = model.next_logits(ids, cache)?.argmax(Some(-1), true)?;
    let mut outputs = cache.arrays();
    outputs.push(&choice);
    async_eval(&outputs)?;
    Ok(choice)
}

impl Engine {
    /// Starts the worker thread and loads the model of `dir` on it.
    pub fn load(dir: &Path) -> Result<Engine> {
        let worker = Worker::spawn("qwen35")?;
        // Keep what MLX holds resident while the engine lives, as mlx-lm does while it generates:
        // otherwise the system may page the weights out between one token and the next.
        let wired_before = worker.run(|| memory::set_wired_limit(memory::recommended_working_set()?))?;
        let dir: PathBuf = dir.to_path_buf();
        let model = worker.own(move || Model::from_dir(&dir))?;
        let config = worker.run_with(&model, |model| Ok(model.config.clone()))?;
        Ok(Engine { worker, model, config, wired_before })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// An empty cache on the worker, for a new conversation.
    pub fn session(&self) -> Result<Session> {
        let config = self.config.clone();
        let state = self.worker.own(move || Ok(Conversation { cache: Cache::new(&config), ahead: None }))?;
        Ok(Session { state })
    }

    /// Reads the prompt into the session in one pass and picks the token that follows it: the
    /// first token of the answer. The step that reads that token is started before this returns.
    pub fn prefill(&self, session: &Session, prompt: Vec<i32>, with_logits: bool) -> Result<First> {
        self.worker.run_with2(&self.model, &session.state, move |model, state| {
            let logits = model.next_logits(&token_ids(&prompt)?, &mut state.cache)?;
            let choice = logits.argmax(Some(-1), true)?;
            // the prompt's computation runs here, for the choice and for what the cache keeps
            let mut outputs = state.cache.arrays();
            outputs.extend([&choice, &logits]);
            eval_all(&outputs)?;
            let logits = match with_logits {
                true => Some(logits.astype(Dtype::Float32)?.to_vec_f32()?),
                false => None,
            };
            let token = choice.item::<u32>()? as i32;
            state.ahead = Some(begin(model, &mut state.cache, &choice)?);
            Ok(First { token, logits })
        })
    }

    /// The next token of the answer: the one that follows the token returned last.
    ///
    /// The step after it is started first, so one step more than was asked for is always under
    /// way; when generation stops, that one was computed for nothing.
    pub fn next(&self, session: &Session) -> Result<i32> {
        self.worker.run_with2(&self.model, &session.state, |model, state| {
            let pending = state.ahead.take().ok_or_else(|| Error::new("no prompt was read into this session"))?;
            let following = begin(model, &mut state.cache, &pending)?;
            // waits for the step that was under way; the one just started carries on
            let token = pending.item::<u32>()? as i32;
            state.ahead = Some(following);
            Ok(token)
        })
    }

    /// Runs `job` on the worker with the model, for what the methods here do not cover.
    pub fn with_model<T, F>(&self, job: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Model) -> Result<T> + Send + 'static,
    {
        self.worker.run_with(&self.model, job)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // on the worker, after every job queued so far, the release of the sessions included: the
        // limit is not to change under a computation that is still running
        let before = self.wired_before;
        let _ = self.worker.run(move || memory::set_wired_limit(before));
    }
}
