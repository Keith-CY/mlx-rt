//! Reading a long prompt in chunks, one chunk per step, so that other tasks get in between.
//!
//! A prompt of 16k tokens read in one evaluation keeps the GPU for many seconds, and nothing can
//! run before it ends: the worker's order decides only which step starts next. Read in chunks, a
//! request of a higher priority waits for one chunk instead, and with yield points between the
//! layers of the forward pass for one layer. [`Prefill`] is that loop as a task, and [`ChunkSize`]
//! says how long a chunk is: a number of tokens, or the number of tokens that takes about a given
//! time.
//!
//! The loop is mlx-lm's (`generate_step` in `mlx_lm/generate.py`, MIT license): build a chunk's
//! graph, evaluate the cache's arrays and nothing else, give MLX's cache of free buffers back, and
//! leave the last piece of the prompt for the step that makes the result.
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::error::{Error, Result};
use crate::eval::eval_all;
use crate::memory;
use crate::worker::{Cx, Owned, Priority, Step, Task, Worker};

/// How many tokens a chunk of a [`Prefill`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSize {
    /// Always this many, except the last chunk, which is what is left: the pieces of
    /// `tokens.chunks(n)`.
    Fixed(usize),
    /// As many as take about `step` to read, as measured on the chunks before. The first chunk
    /// has `min` tokens; each later one is sized from the time the one before took, to the
    /// nearest multiple of `min`, at most `max`, and at most twice and at least half the one
    /// before. A chunk that was cut short of its size and still read within `step`, such as the
    /// end of a prompt, leaves the size as it is ([`Chunker::took`]).
    ///
    /// Multiples of `min` keep the number of shapes a prefill runs on small: a new shape can be
    /// slower the first time it runs. The limits on change keep one chunk timed during a passing
    /// load from swinging the size far.
    Target {
        /// The time one chunk should take, from building its graph to the end of its evaluation
        step: Duration,
        /// The first chunk's size and the unit of every size
        min: usize,
        /// The largest chunk
        max: usize,
    },
    /// Of `min`, twice `min`, four times and so on below `max`, and `max`, the size whose
    /// chunks were read in the least time per token, as measured on the chunks before: the
    /// fastest pieces for the machine and the model, where nobody waits for a chunk's end. That
    /// size differs between them: of 512, 1024 and 2048 tokens, an Apple M6 read Qwen3.5-9B
    /// (4-bit) fastest in pieces of 512 and 1024, about a tenth faster than in pieces of 2048,
    /// and Qwen4-35B-A3B in pieces of 2048, while an M3 Ultra read Qwen4-35B-A3B fastest in
    /// pieces of 1024 (docs/bench.md).
    ///
    /// Each size is tried on two chunks first: the smallest first up to the largest, then back
    /// down, so that the sizes are tried as far into their prompts on the whole. A chunk's time
    /// per token grows with the tokens before it, which its attention reads, so a size counts
    /// with the times of its chunks less what one slope over all chunks' positions gives
    /// ([`Chunker::took_at`]), and with the best of its last eight: one chunk read during a
    /// passing load does not move the choice. The fastest is read after that, and after every
    /// 32 chunks one of the size tried longest ago, for rates that change. Only a chunk of the
    /// size asked for counts: one cut short, such as the end of a prompt, says nothing of it.
    Fastest {
        /// The smallest size, the first tried
        min: usize,
        /// The largest size
        max: usize,
    },
}

/// A target of 300 ms, with chunks of 128 to 2048 tokens.
///
/// Measured with `sched_bench` on Qwen3.5-9B (4-bit) on an M3 Ultra, while the machine was under
/// other load (indicative numbers, not final ones): a chunk of 256 tokens took about 0.28 s, one of
/// 512 about 0.5 s and one of 2048 about 2 s; against 2048-token chunks, chunks of 1024 kept 98 %
/// of the throughput, 512 85 to 92 %, 256 about 87 % and 128 71 %. A short request that arrived
/// during a long prompt read in 512-token chunks had its first token after at most 0.52 s (95th
/// percentile), against 23 s for the prompt read in one piece. 300 ms gives chunks of about 256
/// tokens there: a wait of about a third of a second for a request of a higher priority, for
/// about a tenth of the prompt's throughput. 128 is where the throughput falls off; 2048 is
/// mlx-lm's default chunk.
impl Default for ChunkSize {
    fn default() -> ChunkSize {
        ChunkSize::Target { step: Duration::from_millis(300), min: 128, max: 2048 }
    }
}

/// Picks the size of each chunk of a prompt, as [`ChunkSize`] says. [`Prefill`] uses it; a task
/// that reads a prompt its own way can use it as well.
///
/// ```
/// use std::time::Duration;
///
/// use mlx_rt::{ChunkSize, Chunker};
///
/// let size = ChunkSize::Target { step: Duration::from_millis(300), min: 128, max: 2048 };
/// let mut chunker = Chunker::new(size).unwrap();
/// assert_eq!(chunker.size(), 128);
/// // 128 tokens took 150 ms: 256 would take about 300
/// chunker.took(128, Duration::from_millis(150));
/// assert_eq!(chunker.size(), 256);
/// // 256 took 500 ms: 154 would take 300, and the nearest multiple of 128 is 128
/// chunker.took(256, Duration::from_millis(500));
/// assert_eq!(chunker.size(), 128);
/// ```
#[derive(Clone, Debug)]
pub struct Chunker {
    size: ChunkSize,
    next: usize,
    /// Where the chunk after the last one told starts
    at: usize,
    /// With [`ChunkSize::Fastest`], each size and its last chunks, the smallest first
    tried: Vec<Tried>,
    /// With [`ChunkSize::Fastest`], the chunks of its sizes told so far
    told: u64,
}

/// A size of [`ChunkSize::Fastest`] and the chunks of it told last.
#[derive(Clone, Debug)]
struct Tried {
    size: usize,
    /// Of each chunk, the middle of its positions and its time per token in seconds, the oldest
    /// first
    chunks: VecDeque<(f64, f64)>,
    /// [`Chunker::told`] when one was told last
    last: u64,
}

/// The chunks of each size of [`ChunkSize::Fastest`] that a size counts with
const KEPT: usize = 8;
/// With [`ChunkSize::Fastest`], one chunk of another size after this many
const AGAIN: u64 = 32;

impl Chunker {
    /// An error for a size of 0, a `min` of 0 or above `max`, and a target of no time.
    pub fn new(size: ChunkSize) -> Result<Chunker> {
        let next = match size {
            ChunkSize::Fixed(tokens) if tokens > 0 => tokens,
            ChunkSize::Target { step, min, max } if min > 0 && min <= max && !step.is_zero() => min,
            ChunkSize::Fastest { min, max } if min > 0 && min <= max => min,
            _ => return Err(Error::new(format!("{size:?}: chunks of no tokens, a min above max, or no time"))),
        };
        let mut tried = Vec::new();
        if let ChunkSize::Fastest { min, max } = size {
            let mut size = min;
            while size < max {
                tried.push(Tried { size, chunks: VecDeque::new(), last: 0 });
                size = size.saturating_mul(2);
            }
            tried.push(Tried { size: max, chunks: VecDeque::new(), last: 0 });
        }
        Ok(Chunker { size, next, at: 0, tried, told: 0 })
    }

    /// The number of tokens of the next chunk.
    pub fn size(&self) -> usize {
        self.next
    }

    /// Tells the chunker that a chunk of `tokens` took `time`. With a time target, the size of
    /// the next chunk follows from it; with a fixed size nothing changes.
    ///
    /// A chunk of fewer tokens than [`Chunker::size`], cut short by the end of its prompt or by
    /// whoever reads it, changes the size only if it took longer than the target all the same.
    /// Within the target it says nothing of the size asked for: a pass costs some time whatever
    /// it reads, so the rate of a short chunk is below that of a full one, and the last few
    /// tokens of a prompt would send the next prompt back to chunks of `min`.
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use mlx_rt::{ChunkSize, Chunker};
    ///
    /// let size = ChunkSize::Target { step: Duration::from_millis(300), min: 128, max: 2048 };
    /// let mut chunker = Chunker::new(size).unwrap();
    /// chunker.took(128, Duration::from_millis(100));
    /// chunker.took(256, Duration::from_millis(150));
    /// assert_eq!(chunker.size(), 512);
    /// // the 20 tokens a prompt ended with, in 40 ms: the next prompt starts with 512 again
    /// chunker.took(20, Duration::from_millis(40));
    /// assert_eq!(chunker.size(), 512);
    /// // 200 tokens that took longer than the target shorten the chunks as before
    /// chunker.took(200, Duration::from_millis(600));
    /// assert_eq!(chunker.size(), 128);
    /// ```
    ///
    /// The chunk is taken to follow the one told before it, or to start a prompt's tokens when it
    /// is the first: [`Chunker::took_at`] tells one that starts elsewhere.
    pub fn took(&mut self, tokens: usize, time: Duration) {
        self.took_at(self.at, tokens, time);
    }

    /// As [`Chunker::took`], of a chunk whose first token is at position `at` of its sequence:
    /// the tokens before it, such as those of a prefix found cached. With
    /// [`ChunkSize::Fastest`] a chunk's time per token is compared at its position, as its
    /// attention reads the tokens before it.
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use mlx_rt::{ChunkSize, Chunker};
    ///
    /// let mut chunker = Chunker::new(ChunkSize::Fastest { min: 512, max: 2048 }).unwrap();
    /// // two prompts, each size once in each: up from the smallest, then down
    /// let chunks = [(0, 512, 500), (512, 1024, 950), (1536, 2048, 2000), (0, 2048, 1960), (2048, 1024, 960), (3072, 512, 530)];
    /// for (at, tokens, ms) in chunks {
    ///     assert_eq!(chunker.size(), tokens);
    ///     chunker.took_at(at, tokens, Duration::from_millis(ms));
    /// }
    /// // 1024 read the fastest per token
    /// assert_eq!(chunker.size(), 1024);
    /// // a chunk cut short by the end of a prompt says nothing of the size
    /// chunker.took_at(4096, 300, Duration::from_millis(250));
    /// assert_eq!(chunker.size(), 1024);
    /// ```
    pub fn took_at(&mut self, at: usize, tokens: usize, time: Duration) {
        self.at = at + tokens;
        let (step, min, max) = match self.size {
            ChunkSize::Target { step, min, max } => (step, min, max),
            ChunkSize::Fixed(_) => return,
            ChunkSize::Fastest { .. } => return self.fastest(at, tokens, time),
        };
        if tokens == 0 || (tokens < self.next && time <= step) {
            return;
        }
        let tokens = tokens as f64;
        // what would have taken the target at the rate of this chunk
        let wanted = tokens * step.as_secs_f64() / time.as_secs_f64().max(1e-6);
        let wanted = wanted.clamp(tokens / 2.0, tokens * 2.0);
        let units = (wanted / min as f64).round().max(1.0) as usize;
        self.next = (units * min).min(max);
    }

    /// [`ChunkSize::Fastest`]: counts a chunk of the size asked for, and picks the next size.
    fn fastest(&mut self, at: usize, tokens: usize, time: Duration) {
        if tokens == 0 || tokens != self.next {
            return;
        }
        let Some(tried) = self.tried.iter_mut().find(|t| t.size == tokens) else {
            return;
        };
        self.told += 1;
        if tried.chunks.len() == KEPT {
            tried.chunks.pop_front();
        }
        tried.chunks.push_back((at as f64 + tokens as f64 / 2.0, time.as_secs_f64() / tokens as f64));
        tried.last = self.told;
        self.next = self.fastest_next();
    }

    /// The size of the next chunk of [`ChunkSize::Fastest`].
    fn fastest_next(&self) -> usize {
        // each size twice first: up from the smallest, then down from the largest
        let first = self.tried.iter().map(|t| t.size);
        if let Some(size) = first.clone().chain(first.rev()).nth(self.told as usize) {
            return size;
        }
        // one slope over the positions within the chunks of each size, so that sizes tried at
        // other positions are compared at the same one: none below 0, as attention only adds
        let (mut products, mut squares) = (0.0, 0.0);
        for tried in &self.tried {
            let n = tried.chunks.len() as f64;
            let (at, per) = tried.chunks.iter().fold((0.0, 0.0), |(a, p), &(x, y)| (a + x / n, p + y / n));
            for &(x, y) in &tried.chunks {
                products += (x - at) * (y - per);
                squares += (x - at) * (x - at);
            }
        }
        let slope = if squares > 0.0 { (products / squares).max(0.0) } else { 0.0 };
        let score = |t: &Tried| t.chunks.iter().map(|&(x, y)| y - slope * x).fold(f64::INFINITY, f64::min);
        let best = self.tried.iter().min_by(|a, b| score(a).total_cmp(&score(b))).map_or(self.next, |t| t.size);
        if self.told % AGAIN == 0 {
            if let Some(other) = self.tried.iter().filter(|t| t.size != best).min_by_key(|t| t.last) {
                return other.size;
            }
        }
        best
    }
}

/// A prompt read into a cache as a task, one chunk per step.
///
/// A prompt of many thousand tokens read in one evaluation keeps the GPU for seconds, and nothing
/// else starts before it ends. Read in chunks, a request of a higher priority waits for one chunk
/// instead.
///
/// Each step but the last takes the next chunk of the prompt, has `chunk` build the graph that
/// reads it, evaluates the arrays `chunk` returns (the cache's) and, unless told otherwise, gives
/// MLX's cache of free buffers back ([`memory::clear_cache`]). The last step hands what is left of
/// the prompt to `finish`, which reads it and makes the task's result, such as the first token.
/// Between two steps the worker runs the steps of tasks with a higher priority, and with
/// [`Prefill::spawn_yielding`] also between two layers of a chunk. This is the loop with which
/// mlx-lm reads a prompt (`generate_step` in `mlx_lm/generate.py`).
///
/// The defaults: [`ChunkSize::default`] (a target of 300 ms), [`Priority::Normal`], and the cache
/// cleared after every chunk. Clearing takes 2.5 to 4.6 ms on the model and machine of
/// [`ChunkSize::default`], about 1 % of a 300 ms chunk; without it MLX's cache grew to 7.7 to 25 GiB
/// during one prompt of 16k tokens (depending on the chunk size), with it it stayed under 3 GiB.
///
/// A prompt read twice with the same chunks gives the same result bit for bit, with yield points
/// or without. Read with other chunks, or at once, it can differ in the last bits where MLX runs
/// another kernel for another shape: its quantized matrix product does for a product of few rows
/// (in the tests, a piece of 16 tokens or fewer). A time target picks the chunks by the clock, so
/// two runs of it may not read the same chunks.
///
/// ```
/// use mlx_rt::{Array, ChunkSize, Dtype, Prefill, Priority, Worker};
///
/// // what reading `ids` adds to the sum: a stand-in for a forward pass
/// fn read(weight: &Array, ids: &[i32]) -> mlx_rt::Result<Array> {
///     let ids = Array::from_i32(ids, &[ids.len() as i32])?.astype(Dtype::Float32)?;
///     ids.mul(weight)?.sum(None, false)
/// }
///
/// let worker = Worker::spawn("prefill").unwrap();
/// // stand-ins for a model and its cache: a weight, and the weighted sum of what was read
/// let model = worker.own(|| Array::scalar(2.0f32)).unwrap();
/// let cache = worker.own(|| Array::scalar(0.0f32)).unwrap();
/// let tokens: Vec<i32> = (1..=1000).collect();
/// let task = Prefill::new(tokens).chunks(ChunkSize::Fixed(256)).priority(Priority::Background).spawn(
///     &worker,
///     &model,
///     &cache,
///     // three chunks of 256: build the step, return what to evaluate
///     |weight, sum, ids| {
///         *sum = sum.add(&read(weight, ids)?)?;
///         Ok(vec![sum.clone()])
///     },
///     // the 232 tokens left: the result
///     |weight, sum, ids| sum.add(&read(weight, ids)?)?.item_f32(),
/// );
/// assert_eq!(task.wait().unwrap(), 1001000.0);
/// ```
pub struct Prefill<I> {
    tokens: Vec<I>,
    size: ChunkSize,
    priority: Priority,
    clear_cache: bool,
}

impl<I: Send + 'static> Prefill<I> {
    /// A prefill of `tokens` with the defaults.
    pub fn new(tokens: Vec<I>) -> Prefill<I> {
        Prefill { tokens, size: ChunkSize::default(), priority: Priority::Normal, clear_cache: true }
    }

    /// How long the chunks are.
    pub fn chunks(self, size: ChunkSize) -> Prefill<I> {
        Prefill { size, ..self }
    }

    /// The task's priority. It can be changed while the task runs with [`Task::set_priority`].
    pub fn priority(self, priority: Priority) -> Prefill<I> {
        Prefill { priority, ..self }
    }

    /// Whether MLX's cache of free buffers is given back after every chunk.
    pub fn clear_cache(self, after_every_chunk: bool) -> Prefill<I> {
        Prefill { clear_cache: after_every_chunk, ..self }
    }

    /// Queues the task on `worker`, with `model` and `cache` borrowed for each step: `chunk` for
    /// every chunk but the last, `finish` for the last. The task holds handles to both values
    /// until it ends.
    ///
    /// No tokens is an error, and so is an invalid [`ChunkSize`]; the task ends with it at its
    /// first step.
    pub fn spawn<M, C, T, F, G>(
        self,
        worker: &Worker,
        model: &Owned<M>,
        cache: &Owned<C>,
        mut chunk: F,
        finish: G,
    ) -> Task<T>
    where
        M: 'static,
        C: 'static,
        T: Send + 'static,
        F: FnMut(&mut M, &mut C, &[I]) -> Result<Vec<Array>> + Send + 'static,
        G: FnOnce(&mut M, &mut C, &[I]) -> Result<T> + Send + 'static,
    {
        let (model, cache) = (model.clone(), cache.clone());
        let mut finish = Some(finish);
        self.spawn_pieces(worker, move |cx, piece, last| {
            // both borrowed before anything else: a step that is called again, because it was let
            // in at a yield point and found a value lent, finds `finish` where it was
            cx.with2(&model, &cache, |model, cache| match last {
                false => evaluate(chunk(model, cache, piece)?).map(|_| None),
                true => {
                    let finish = finish.take().ok_or_else(read_twice)?;
                    finish(model, cache, piece).map(Some)
                }
            })
        })
    }

    /// [`Prefill::spawn`] for a forward pass that lets more urgent tasks in between its layers.
    ///
    /// `chunk` and `finish` get the step's [`Cx`] as well, to call [`Cx::yield_point`] with
    /// between two layers: a request of a higher priority then waits for one layer of a chunk
    /// instead of the whole chunk. When nobody is waiting, every yield point costs an evaluation;
    /// see [`Cx::yield_point`] for what that was measured to cost. At [`Priority::Interactive`]
    /// nothing can be more urgent and the yield points do nothing.
    ///
    /// The model is borrowed to read it and the cache to change it, so the tasks let in can use the
    /// same model, with a cache of their own, while the prompt is being read; a forward pass takes
    /// its model by `&` anyway. A task let in that asks for this cache, or to change the model,
    /// runs once the step has returned instead.
    ///
    /// A chunk is timed without what the tasks let in took ([`Cx::yielded`]), so a time target
    /// still sizes the chunks by the speed of the prompt alone. With the same chunks, a prompt read
    /// with yield points gives the same result, bit for bit, as without.
    ///
    /// ```
    /// use mlx_rt::{Array, ChunkSize, Dtype, Prefill, Priority, Worker};
    ///
    /// // a stand-in for a layer of a model: adds the weighted tokens to the stream
    /// fn layer(weight: &Array, ids: &[i32], stream: &Array) -> mlx_rt::Result<Array> {
    ///     let ids = Array::from_i32(ids, &[ids.len() as i32])?.astype(Dtype::Float32)?;
    ///     stream.add(&ids.mul(weight)?.sum(None, false)?)
    /// }
    ///
    /// let worker = Worker::spawn("prefill").unwrap();
    /// let model = worker.own(|| Array::scalar(2.0f32)).unwrap();
    /// let cache = worker.own(|| Array::scalar(0.0f32)).unwrap();
    /// let tokens: Vec<i32> = (1..=1000).collect();
    /// let task = Prefill::new(tokens).chunks(ChunkSize::Fixed(256)).priority(Priority::Background).spawn_yielding(
    ///     &worker,
    ///     &model,
    ///     &cache,
    ///     // two layers, and a yield point between them
    ///     |weight, sum, ids, cx| {
    ///         let first = layer(weight, ids, sum)?;
    ///         cx.yield_point(&[&first])?;
    ///         *sum = layer(weight, ids, &first)?;
    ///         Ok(vec![sum.clone()])
    ///     },
    ///     |weight, sum, ids, cx| {
    ///         let first = layer(weight, ids, sum)?;
    ///         cx.yield_point(&[&first])?;
    ///         layer(weight, ids, &first)?.item_f32()
    ///     },
    /// );
    /// assert_eq!(task.wait().unwrap(), 2002000.0);
    /// ```
    pub fn spawn_yielding<M, C, T, F, G>(
        self,
        worker: &Worker,
        model: &Owned<M>,
        cache: &Owned<C>,
        mut chunk: F,
        finish: G,
    ) -> Task<T>
    where
        M: 'static,
        C: 'static,
        T: Send + 'static,
        F: FnMut(&M, &mut C, &[I], &mut Cx<'_>) -> Result<Vec<Array>> + Send + 'static,
        G: FnOnce(&M, &mut C, &[I], &mut Cx<'_>) -> Result<T> + Send + 'static,
    {
        let (model, cache) = (model.clone(), cache.clone());
        let mut finish = Some(finish);
        self.spawn_pieces(worker, move |cx, piece, last| {
            // both borrowed before anything else, as in `spawn`
            let read = cx.borrow(&model)?;
            let mut written = cx.borrow_mut(&cache)?;
            match last {
                false => evaluate(chunk(&*read, &mut *written, piece, cx)?).map(|_| None),
                true => {
                    let finish = finish.take().ok_or_else(read_twice)?;
                    finish(&*read, &mut *written, piece, cx).map(Some)
                }
            }
        })
    }

    /// The loop of both: `piece` reads a piece of the prompt and, for the last, makes the result.
    fn spawn_pieces<T, F>(self, worker: &Worker, mut piece: F) -> Task<T>
    where
        T: Send + 'static,
        F: FnMut(&mut Cx<'_>, &[I], bool) -> Result<Option<T>> + Send + 'static,
    {
        let Prefill { tokens, size, priority, clear_cache } = self;
        let mut chunker = match Chunker::new(size) {
            Ok(chunker) => chunker,
            Err(error) => return worker.spawn_task(priority, move |_: &mut Cx<'_>| Err(error.clone())),
        };
        let mut read = 0;
        worker.spawn_task(priority, move |cx: &mut Cx<'_>| {
            let rest = &tokens[read..];
            if rest.is_empty() {
                return Err(Error::new("a prefill of no tokens"));
            }
            let size = chunker.size();
            if rest.len() > size {
                let start = Instant::now();
                piece(cx, &rest[..size], false)?;
                if clear_cache {
                    memory::clear_cache()?;
                }
                // what the tasks let in at its yield points took is not the chunk's time
                chunker.took(size, start.elapsed().saturating_sub(cx.yielded()));
                read += size;
                return Ok(Step::More);
            }
            let result = piece(cx, rest, true)?;
            result.map(Step::Done).ok_or_else(|| Error::new("the last piece of a prefill made no result"))
        })
    }
}

/// Evaluates what a chunk returned.
fn evaluate(arrays: Vec<Array>) -> Result<()> {
    eval_all(&arrays.iter().collect::<Vec<_>>())
}

fn read_twice() -> Error {
    Error::new("the last chunk of a prefill was read twice")
}
