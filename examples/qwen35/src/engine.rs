//! The model on its own thread.
//!
//! Arrays stay on the thread that made them, so the model and every conversation's cache live on
//! a [`Worker`] and the rest of the program holds handles. What crosses between the threads is
//! plain data: token ids in, a token id and numbers out.
use std::path::{Path, PathBuf};

use mlx_rt::{eval_all, memory, Dtype, Owned, Result, Worker};

use crate::model::{Cache, Config, Model};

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
    cache: Owned<Cache>,
}

/// What came out of reading some tokens.
pub struct Step {
    /// The token with the highest score to come next
    pub token: i32,
    /// The score of every token of the vocabulary, when asked for
    pub logits: Option<Vec<f32>>,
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
        Ok(Session { cache: self.worker.own(move || Ok(Cache::new(&config)))? })
    }

    /// Reads `tokens` into the session, in one pass, and picks the token that follows them.
    /// The first call takes the prompt; each later one the token the call before returned.
    pub fn read(&self, session: &Session, tokens: Vec<i32>, with_logits: bool) -> Result<Step> {
        self.worker.run_with2(&self.model, &session.cache, move |model, cache| {
            let logits = model.next_logits(&tokens, cache)?;
            let choice = logits.argmax(Some(-1), false)?;
            // the step's computation runs here, for the choice and for what the cache keeps
            let mut outputs = cache.arrays();
            outputs.extend([&choice, &logits]);
            eval_all(&outputs)?;
            let logits = match with_logits {
                true => Some(logits.astype(Dtype::Float32)?.to_vec_f32()?),
                false => None,
            };
            Ok(Step { token: choice.item::<u32>()? as i32, logits })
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

    /// How many tokens the session has read.
    pub fn tokens_read(&self, session: &Session) -> Result<usize> {
        self.worker.run_with(&session.cache, |cache| Ok(cache.tokens()))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // on the worker, after every job queued so far: the limit is not to change under a
        // computation that is still running
        let before = self.wired_before;
        let _ = self.worker.run(move || memory::set_wired_limit(before));
    }
}
