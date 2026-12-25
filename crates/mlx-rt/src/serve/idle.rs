//! What a batcher does while it has no request ([`BatcherOptions::idle`](super::BatcherOptions::idle)).
//!
//! A model that has computed nothing for a second or two answers its next request late: the GPU
//! has slowed down, and on a machine short of memory the system may have compressed or swapped
//! the weights meanwhile. A small piece of the model's own work at a regular pace keeps both from
//! happening; a kernel that touches nothing of the model does not (docs/bench.md, "The first
//! token after an idle time"). It costs processor time and power while nobody asks anything, so a
//! batcher does nothing of the kind unless it is told to.
//!
//! The batcher runs the work itself, between steps, and only when it has nothing running,
//! waiting, loading or submitted: a request never shares a step with it. A request submitted
//! while the work runs is looked at when it ends, so it waits for what is left of one run, which
//! is why the work is to be small: one token read by the model is about one decoding step.
//!
//! [`IdleWork::Tokens`] reads tokens with the batcher's model on a cache of one block that is the
//! work's own: no block of the batcher's pools is read or written, no prefix is looked up or
//! kept, nothing is drawn, and no request is counted. The pass is row 0 of that cache: a model
//! that keeps something per row outside the cache it is given (a draft model's context) sees it
//! as a sequence of row 0 that started over.
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::error::{Error, Result};
use crate::eval::eval_all;
use crate::worker::Cx;

use super::batcher::BatchModel;
use super::cache::{Batch, BatchSequence, PagedCache};

/// What a batcher does while it has no request, and how often.
pub struct Idle {
    /// How long the batcher has had nothing to do before the work runs, and from one run to the
    /// next while that lasts
    pub every: Duration,
    pub work: IdleWork,
}

impl Idle {
    /// The model reads `tokens` every `every`.
    pub fn tokens(every: Duration, tokens: Vec<u32>) -> Idle {
        Idle { every, work: IdleWork::Tokens(tokens) }
    }
}

/// The work of an [`Idle`].
pub enum IdleWork {
    /// The model reads these tokens as the start of a sequence, in one pass, and the best score
    /// of the token after them is computed: at least one token, at most a block of them
    /// ([`BatcherOptions::block_size`](super::BatcherOptions::block_size)). The pass is on a
    /// cache of its own.
    Tokens(Vec<u32>),
    /// The caller's own, on the batcher's worker. The batcher looks at no request until it
    /// returns; an error ends the batcher's idle work, not the batcher.
    Run(IdleRun),
}

/// The work of [`IdleWork::Run`].
pub type IdleRun = Box<dyn FnMut(&mut Cx<'_>) -> Result<()> + Send>;

/// An [`Idle`] in a batcher.
pub(crate) struct IdleState {
    every: Duration,
    work: Option<IdleWork>,
    /// When the work runs next, while the batcher has nothing to do
    due: Option<Instant>,
    cache: Option<PagedCache>,
}

impl IdleState {
    pub(crate) fn new(idle: Idle) -> IdleState {
        IdleState { every: idle.every, work: Some(idle.work), due: None, cache: None }
    }

    /// The batcher has work: the time starts again when it has none.
    pub(crate) fn busy(&mut self) {
        self.due = None;
    }

    /// How long until the work runs, the batcher having nothing to do now; zero when it is due.
    /// `None` once the work has failed.
    pub(crate) fn wait(&mut self) -> Option<Duration> {
        self.work.as_ref()?;
        let now = Instant::now();
        let due = *self.due.get_or_insert(now + self.every);
        Some(due.saturating_duration_since(now))
    }

    /// Runs the work, and sets the time of the next run. An error is returned once: the work
    /// does not run again.
    pub(crate) fn run<M: BatchModel>(&mut self, model: &M, cx: &mut Cx<'_>, block_size: i32) -> Result<()> {
        let done = match &mut self.work {
            None => Ok(()),
            Some(IdleWork::Run(run)) => run(cx),
            Some(IdleWork::Tokens(tokens)) => read(model, cx, &mut self.cache, block_size, tokens),
        };
        self.due = Some(Instant::now() + self.every);
        if done.is_err() {
            (self.work, self.cache) = (None, None);
        }
        done
    }
}

/// One pass of `model` over `tokens` at the start of a sequence, on `cache` (made at the first
/// call: one block, one row of state), evaluated.
fn read<M: BatchModel>(
    model: &M,
    cx: &mut Cx<'_>,
    cache: &mut Option<PagedCache>,
    block_size: i32,
    tokens: &[u32],
) -> Result<()> {
    if tokens.is_empty() || tokens.len() > block_size as usize {
        return Err(Error::new(format!("idle work of {} tokens, in blocks of {block_size}", tokens.len())));
    }
    let (cache, block) = match cache {
        Some(cache) => (cache, 0),
        None => {
            let made = cache.insert(PagedCache::new(model.layers(), block_size, 1, 1)?);
            let block = made.allocate().ok_or_else(|| Error::new("a cache of one block has none"))?;
            (made, block)
        }
    };
    let mut batch = Batch::new(block_size);
    batch.push(BatchSequence {
        tokens,
        position: 0,
        table: &[block],
        slot: 0,
        fresh: true,
        sample: true,
        bidirectional: &[],
    })?;
    let logits = {
        let mut view = cache.view(&batch)?;
        model.forward(cx, &batch, &mut view)?
    };
    let best: Array = logits.argmax(Some(-1), false)?;
    let mut arrays = cache.arrays();
    arrays.push(&best);
    eval_all(&arrays)
}
