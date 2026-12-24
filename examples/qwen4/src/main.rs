//! Where the time of Qwen4 goes: a prompt read in chunks, then greedy decode steps, on one
//! sequence through a paged cache, without the batcher.
//!
//! ```text
//! qwen4 --model <directory> [--ids <JSON list of token ids>] [--tokens 2048] [--chunk 2048]
//!       [--steps 64] [--rows 1] [--same] [--mtp] [--draft <directory> [--guesses 7] [--draft-bits 8]]
//!       [--profile [--detail] | --prefix | --prefix-prompt <passes> [--detail] | --shared] [--restore]
//!       [--sorted-from 8] [--stacked-upto 8] [--no-tiles] [--tiles-from 2] [--step-kernels-upto 8] [--no-step-mixed]
//!       [--step-fused-upto 8] [--sent-every 1]
//!       [--table-cache-rows 2097152] [--table-records <file>] [--write-table-records <file>]
//!       [--read-ahead] [--experts-dir <directory> [--experts-gb <GB> | --experts-memory-gb <GB> | --experts-no-limit] [--experts-slots | --experts-slots-copied]
//!       [--experts-slots-from <tokens>] [--experts-count] [--experts-read-none | --experts-read-ahead] [--experts-read-taken]
//!       [--experts-read-threads <n> [--experts-read-unmerged]] [--experts-read-with read|advise|willneed]
//!       [--experts-read-bench <layers>] [--experts-slots-cached <share>] [--experts-overlap]
//!       [--experts-apart]
//!       [--experts-ahead <probability> [--experts-ahead-ms 50]]]
//!       [--again 0] [--trace] [--no-warm]
//! ```
//!
//! Without `--profile` every chunk and every step is one evaluation, as the batcher runs it, and
//! what is printed is the time of each chunk, the prompt's tokens per second, and the median
//! time of a decode step. With it, each part of each layer is evaluated on its own
//! ([`mlx_rt_models::qwen4::model::Probe::mark`]) and the times are summed by part over the
//! layers, for the last chunk and for a decode step (the mean over the steps): the parts do not
//! add up to the unprofiled time, since an evaluation per part waits for the GPU each time and
//! lets no two parts share a command buffer, but they say which parts to look at. `--detail`
//! times the parts inside the mixers and the experts as well ([`mlx_rt_models::profile`]).
//!
//! `--prefix` times decode steps another way: each step is built whole and evaluated up to one
//! of its parts, in one evaluation, then to its end; the steps take the parts in turn. The time
//! up to a part less the time up to the part before it is what the part adds to a step that is
//! one evaluation, and those differences are summed by part over the layers (medians over the
//! steps that stopped at each part; `--steps` should be several times the number of parts,
//! about 290).
//!
//! `--prefix-prompt n` times a chunk of the prompt that way and ends: the prompt is read `n`
//! times, each on a sequence of its own, and the last of its chunks is built whole and evaluated
//! up to one of its parts, the passes taking the parts in turn (about 245 parts, about 935 with
//! `--detail`). `--tokens` and `--chunk` say which chunk that is: `--tokens 1024 --chunk 512`
//! for one of 512 tokens after 512.
//!
//! `--rows n` has every decode step read `n` tokens as a step with proposed tokens does: the
//! token picked and `n - 1` after it, sampled at every one, the state kept after each. The
//! tokens are those the model picks itself one at a time, found by a first pass that is not
//! timed: every step is one whose proposed tokens all hold, over the experts and table rows of
//! real text. With `--same` the proposed tokens are the picked one again instead. `--shared`
//! counts, per step, how many different experts a layer's `8 n` picks are (nothing is timed):
//! what a step could share between its rows. `--restore` has every step of several tokens also
//! compute the state as it was halfway through it, as a step whose later proposed tokens did not
//! hold does. `--sorted-from n` sets from how many tokens the
//! experts' pairs are computed in the order of their experts. `--stacked-upto n` sets up to how many tokens
//! the experts in memory are computed by two kernels a layer (0: never). `--no-tiles` leaves the experts of a
//! piece of a prompt to MLX's kernel for sorted pairs (`Config::experts_tiles`), and `--tiles-from n` sets from how
//! many pairs an expert the model's kernels compute them (`Config::experts_tiles_from`; 4 for MLX's values).
//! `--step-kernels-upto n` sets up to how many
//! tokens the hyper-connections and the shared expert compute their products by the model's own kernels (0: never).
//! `--no-step-mixed` leaves the hyper-connections whose projections are packed differently out of those kernels
//! (`Config::step_kernels_mixed`).
//! `--step-fused-upto n` sets up to how many tokens a layer's experts are four kernels (0: the kernels above
//! alone). `--sent-every n` sends a decode step to the device every `n` layers while the next are built (0: the
//! whole step at once). `--mtp` loads the checkpoint's multi-token-prediction head, which then
//! keeps its cache over the prompt and proposes a token at every row of a decode step. `--draft`
//! loads a DFlash2 draft model, which then guesses `--guesses` tokens after every decode step: the
//! time of a guess is printed apart from the step's, and with `--profile` the time of the draft's
//! parts in place of the step's. `--draft-bits 4|8` packs the draft's matrices at load.
//!
//! `--write-table-records <file>` writes the n-gram table one record per row into a file (as
//! large as the table) and ends: `--table-records <file>`, here and in the server, then reads the
//! rows from it, one read a row instead of three.
//! `--read-ahead` has the whole prompt's rows of the table read ahead on the table's threads from
//! the moment the prompt begins, as the server does: without it each chunk reads its own rows first.
//!
//! `--experts-dir <directory>` leaves the experts in files of that directory, written there if they
//! are missing, and reads them where they lie ([`mlx_rt_models::qwen4::mapped`]), at most
//! `--experts-gb` of them mapped at once. Without `--experts-gb` the limit is chosen for the
//! machine: none where the experts take half its memory at most, and three quarters of its memory
//! where they take more (`--experts-memory-gb` chooses as for a machine of that memory, and
//! `--experts-no-limit` chooses none). Without a limit every expert
//! stays mapped once it was used, and the experts end up taking as much memory as they do in
//! memory, as pages of the files that the system keeps for as long as they are mapped and does
//! not count as memory of the process. With `--experts-slots` the picked experts are put in the
//! slots of stacks and computed as experts in memory are; `--experts-slots-copied` makes a slot a
//! copy in memory of the process in place of the file's pages. Under a limit the slots are for
//! the passes of 32 tokens or more (the pieces of a prompt), and the steps of fewer are left to
//! the experts read one after the other, which have all of `--experts-gb`; without a limit every
//! pass has the slots. `--experts-slots-from n` sets that number of tokens: 1 gives every pass the
//! slots under a limit too, a layer keeping its share of `--experts-gb` in them.
//! `--experts-count` has every expert taken into use looked up in the system's file cache, and
//! prints how many were there and how many pages the others lacked. Those that lack pages are
//! read into the file cache before they are computed, the experts that follow each other in a
//! file together, by `fcntl(F_RDADVISE)`; `--experts-read-none` leaves them to the page faults of
//! the computation, and `--experts-read-ahead` has them read a request an expert, into memory
//! that is dropped. The experts of a pass that are in use already are looked up and read with
//! those being taken into use, as the system may have given up their pages;
//! `--experts-read-taken` leaves those to their page faults. `--experts-read-threads n` has them read by
//! requests that take the experts that follow each other in a file together, on `n` threads
//! (`--experts-read-unmerged`: a request an expert all the same), and
//! `--experts-read-with read|advise|willneed` says how the pages are asked for. With
//! `--experts-read-bench n` nothing is loaded or computed: the first `n` experts' files are brought
//! into the file cache by each way in turn, after the system was asked to give them up, and how
//! fast each was is printed. `--experts-slots-cached share` gives the slots to the passes that have
//! that share of their experts, from 0 to 1, in the file cache, and leaves the others to the experts
//! read one after the other. `--experts-overlap` has a pass of experts read one after the other send
//! those that are in the file cache to the GPU while the others are read. `--experts-apart` has a
//! step of one token compute each of its experts read from files with products of its own, in
//! place of all of them in two calls of one kernel (the same values).
//! `--experts-ahead p` has every layer ask for the experts the layer after it is likely to pick,
//! with a probability of `p` or more, to be read into the file cache while its own are computed:
//! all of the layer's for a pass of many tokens, those it picked last time for a pass of few (for
//! `p` up to 0.37); what no thread got to within `--experts-ahead-ms` (50) is dropped, and what
//! was read for experts that were then used, or not, is printed with the pool's counts.
//! `--again n` reads the prompt once more
//! after the steps and takes the steps again, `n` times, each timed. `--trace` prints every decode step's token, its logit and how far
//! the next token's is below it, to compare two runs.
//!
//! `--no-warm` leaves out the pass that is not timed: the prompt timed is then the first thing the
//! process computes, with the kernels compiled and the files read for the first time inside it, as
//! the first request of a server that has just started finds them.
//!
//! The prompt is the first `--tokens` ids of `--ids`, repeated if they are fewer; without
//! `--ids`, ids made up from a counter, whose experts and table rows are spread as no text's are.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use mlx_rt::serve::{Batch, BatchSequence, PagedCache};
use mlx_rt::{eval_all, memory, Array, Dtype, Parameters, Result, StoredArrays};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::dflash::{greedy, Dflash, Drafted};
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::TableOptions;
use mlx_rt_models::Checkpoint;

const BLOCK: i32 = 32;

struct Sequence {
    cache: PagedCache,
    table: Vec<u32>,
    tokens: Vec<u32>,
    /// Whether a profile also times the parts inside the mixers and the experts
    detail: bool,
    /// Whether the model's head keeps its cache and proposes
    head: bool,
    /// Whether a step of several tokens then computes the state as it was halfway through
    restore: bool,
}

/// How a pass is timed.
enum Timing<'a> {
    /// One evaluation
    Whole,
    /// An evaluation per part
    Parts(&'a mut Parts),
    /// One evaluation up to the `cut`-th part, timed, then the rest: `seen` gets the names of the
    /// parts, in order, and the seconds of the first evaluation
    Prefix { cut: usize, seen: &'a mut (Vec<&'static str>, f64) },
    /// One evaluation, and the experts every layer picked: `shared` gets, per layer, how many
    /// different experts the pass's tokens picked
    Shared(&'a mut Picked),
}

/// With `--shared`: per pass and layer, how many different experts were picked; each layer's
/// experts of the last pass, and how many of the experts picked since (`of`) the layer had
/// picked in the pass before (`again`).
#[derive(Default)]
struct Picked {
    different: Vec<usize>,
    last: Vec<Vec<u32>>,
    again: usize,
    of: usize,
}

/// A part of a pass: its name, the array it built, and the layer it is in.
type Marked = (&'static str, Array, usize);

/// The seconds of each part, in the order first seen.
#[derive(Default)]
struct Parts {
    order: Vec<&'static str>,
    seconds: BTreeMap<&'static str, f64>,
}

impl Parts {
    fn add(&mut self, name: &'static str, seconds: f64) {
        if !self.seconds.contains_key(name) {
            self.order.push(name);
        }
        *self.seconds.entry(name).or_default() += seconds;
    }

    fn merge(&mut self, other: &Parts) {
        for name in &other.order {
            self.add(name, other.seconds[name]);
        }
    }

    fn print(&self, title: &str, passes: usize, whole: f64) {
        let total: f64 = self.seconds.values().sum();
        println!(
            "{title}: parts sum to {:.2} ms a pass ({:.2} ms in one evaluation)",
            1e3 * total / passes as f64,
            1e3 * whole
        );
        for name in &self.order {
            let seconds = self.seconds[name];
            println!("  {name:<22} {:>9.3} ms  {:>5.1} %", 1e3 * seconds / passes as f64, 100.0 * seconds / total);
        }
    }
}

impl Sequence {
    /// With `restore`, computes the state kept in the middle of a step, as a step whose later
    /// proposed tokens did not hold has it computed to go on from. The states a step keeps
    /// inside its span are otherwise dropped unread, as the batcher drops those it does not go
    /// on from. The sequence itself goes on from the step's end.
    fn restore(&self, kept: Vec<(u32, usize, Vec<Array>)>) -> Result<()> {
        if let (true, Some((_, _, state))) = (self.restore, kept.get(kept.len() / 2)) {
            eval_all(&state.iter().collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// Reads `tokens` after those read; the scores of the next token after the last, or with
    /// `checked` after each. With the head, the scores it proposes from are computed too.
    fn read(&mut self, model: &Model, tokens: &[u32], checked: bool, timing: Timing<'_>) -> Result<Array> {
        let position = self.tokens.len();
        while self.table.len() * (BLOCK as usize) < position + tokens.len() {
            self.table.push(self.cache.allocate().ok_or_else(|| mlx_rt::Error::new("the cache is full"))?);
        }
        let mut batch = Batch::new(BLOCK);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: true,
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        if checked && tokens.len() > 1 {
            batch.sample_every(0)?;
            batch.keep_state(0, &(1..tokens.len()).collect::<Vec<_>>())?;
        }
        let rows = batch.samples();
        // what the head proposes from, for every sampling row of a decode step; over a prompt it
        // keeps its cache only
        let head = self.head.then_some(model.mtp.as_ref()).flatten();
        let decoding = checked || tokens.len() == 1;
        let propose = |h: &Array, logits: &Array, view: &mut mlx_rt::serve::CacheView<'_>| -> Result<Option<Array>> {
            let Some(mtp) = head else { return Ok(None) };
            view.put_aside(mtp.cache.attention, vec![h.clone()]);
            let picked = logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?;
            let wanted: Vec<usize> = if decoding { (0..rows).collect() } else { Vec::new() };
            model.propose(&batch, view, &picked, &wanted)
        };
        let logits = match timing {
            Timing::Whole => {
                let (logits, proposal) = {
                    let mut view = self.cache.view(&batch)?;
                    let hidden = model.hidden_batch(&batch, &mut view)?;
                    let logits = model.final_logits(&hidden.take(batch.sample_rows()?, 0)?)?;
                    let proposal = propose(&hidden, &logits, &mut view)?;
                    (logits, proposal)
                };
                let kept = self.cache.take_kept()?;
                let mut arrays = self.cache.arrays();
                arrays.extend(self.cache.state_arrays());
                arrays.push(&logits);
                arrays.extend(&proposal);
                eval_all(&arrays)?;
                self.restore(kept)?;
                logits
            }
            Timing::Parts(parts) => {
                // one clock and one list of parts for the marks between a layer's parts and, with
                // `detail`, for those inside the mixers and the experts
                let seen = Rc::new(RefCell::new(Parts::default()));
                let clock = Rc::new(Cell::new(Instant::now()));
                let stamp = |seen: &RefCell<Parts>, clock: &Cell<Instant>, name: &'static str| {
                    let now = Instant::now();
                    seen.borrow_mut().add(name, (now - clock.get()).as_secs_f64());
                    clock.set(now);
                };
                let (inner_seen, inner_clock) = (seen.clone(), clock.clone());
                mlx_rt_models::profile::set(self.detail.then(|| -> mlx_rt_models::profile::Hook {
                    Box::new(move |name, built| {
                        built.eval()?;
                        stamp(&inner_seen, &inner_clock, name);
                        Ok(())
                    })
                }));
                let mut mark = |name: &'static str, built: &Array| -> Result<()> {
                    built.eval()?;
                    stamp(&seen, &clock, name);
                    Ok(())
                };
                let mut view = self.cache.view(&batch)?;
                let mut visit = |_: usize, h: Array, probe: mlx_rt_models::qwen4::model::Probe<'_>| -> Result<Array> {
                    drop(probe);
                    Ok(h)
                };
                let hidden = model.hidden_layerwise(&batch, &mut view, &mut visit, Some(&mut mark), true);
                mlx_rt_models::profile::set(None);
                let hidden = hidden?;
                let (mixed, logits) = model.final_parts(&hidden.take(batch.sample_rows()?, 0)?)?;
                let proposal = propose(&hidden, &logits, &mut view)?;
                drop(view);
                self.cache.take_kept()?;
                mixed.eval()?;
                stamp(&seen, &clock, "final mix");
                logits.eval()?;
                stamp(&seen, &clock, "head");
                if let Some(proposal) = &proposal {
                    proposal.eval()?;
                    stamp(&seen, &clock, "proposal");
                }
                let mut arrays = self.cache.arrays();
                arrays.extend(self.cache.state_arrays());
                eval_all(&arrays)?;
                stamp(&seen, &clock, "cache writes");
                parts.merge(&seen.borrow());
                logits
            }
            Timing::Shared(shared) => {
                let mut inputs: Vec<Array> = Vec::new();
                let mut view = self.cache.view(&batch)?;
                let hidden = {
                    let mut mark = |name: &'static str, built: &Array| -> Result<()> {
                        if name == "mix before experts" {
                            inputs.push(built.clone());
                        }
                        Ok(())
                    };
                    let mut visit =
                        |_: usize, h: Array, probe: mlx_rt_models::qwen4::model::Probe<'_>| -> Result<Array> {
                            drop(probe);
                            Ok(h)
                        };
                    model.hidden_layerwise(&batch, &mut view, &mut visit, Some(&mut mark), true)?
                };
                let logits = model.final_logits(&hidden.take(batch.sample_rows()?, 0)?)?;
                let proposal = propose(&hidden, &logits, &mut view)?;
                drop(view);
                self.cache.take_kept()?;
                let picked: Vec<Array> = model
                    .layers
                    .iter()
                    .zip(&inputs)
                    .map(|(layer, x)| Ok(layer.experts.route(x)?.experts))
                    .collect::<Result<_>>()?;
                let mut arrays = self.cache.arrays();
                arrays.extend(self.cache.state_arrays());
                arrays.push(&logits);
                arrays.extend(&proposal);
                arrays.extend(&picked);
                eval_all(&arrays)?;
                for (layer, experts) in picked.iter().enumerate() {
                    let mut ids = experts.astype(Dtype::Uint32)?.reshape(&[-1])?.to_vec::<u32>()?;
                    ids.sort_unstable();
                    ids.dedup();
                    shared.different.push(ids.len());
                    match shared.last.get_mut(layer) {
                        Some(last) => {
                            shared.again += ids.iter().filter(|id| last.binary_search(id).is_ok()).count();
                            shared.of += ids.len();
                            *last = ids;
                        }
                        None => shared.last.push(ids),
                    }
                }
                logits
            }
            Timing::Prefix { cut, seen } => {
                // the parts of the step and the layer each is in, nothing evaluated
                let layer = Rc::new(Cell::new(0usize));
                let marks: Rc<RefCell<Vec<Marked>>> = Rc::default();
                // with `detail`, the parts inside the mixers and the experts as well
                let (inner_marks, inner_layer) = (marks.clone(), layer.clone());
                mlx_rt_models::profile::set(self.detail.then(|| -> mlx_rt_models::profile::Hook {
                    Box::new(move |name, built| {
                        inner_marks.borrow_mut().push((name, built.clone(), inner_layer.get()));
                        Ok(())
                    })
                }));
                let mut view = self.cache.view(&batch)?;
                let hidden = {
                    let mut mark = |name: &'static str, built: &Array| -> Result<()> {
                        marks.borrow_mut().push((name, built.clone(), layer.get()));
                        Ok(())
                    };
                    let mut visit =
                        |index: usize, h: Array, probe: mlx_rt_models::qwen4::model::Probe<'_>| -> Result<Array> {
                            drop(probe);
                            layer.set(index + 1);
                            Ok(h)
                        };
                    model.hidden_layerwise(&batch, &mut view, &mut visit, Some(&mut mark), true)
                };
                mlx_rt_models::profile::set(None);
                let hidden = hidden?;
                let mut marks = marks.take();
                let layers = model.layers.len();
                let (mixed, logits) = model.final_parts(&hidden.take(batch.sample_rows()?, 0)?)?;
                marks.push(("final mix", mixed, layers));
                marks.push(("head", logits.clone(), layers));
                let proposal = propose(&hidden, &logits, &mut view)?;
                if let Some(proposal) = &proposal {
                    marks.push(("proposal", proposal.clone(), layers));
                }
                // what each layer wrote to the cache: evaluated with the first part after the layer
                let written: Vec<Vec<Array>> =
                    (0..layers).map(|index| model.written(index, &view).into_iter().cloned().collect()).collect();
                drop(view);
                self.cache.take_kept()?;
                let cut = cut % marks.len();
                let mut first: Vec<&Array> = vec![&marks[cut].1];
                first.extend(written[..marks[cut].2].iter().flatten());
                let at = Instant::now();
                eval_all(&first)?;
                seen.1 = at.elapsed().as_secs_f64();
                seen.0 = marks.iter().map(|mark| mark.0).collect();
                let mut arrays = self.cache.arrays();
                arrays.extend(self.cache.state_arrays());
                arrays.push(&logits);
                arrays.extend(&proposal);
                eval_all(&arrays)?;
                logits
            }
        };
        self.tokens.extend_from_slice(tokens);
        Ok(logits)
    }
}

/// What the pool of the experts' files has done, and with `--experts-count` where it found the
/// experts it took into use.
fn in_files(pool: &mlx_rt::MappedPool) -> String {
    let reads = pool.reads();
    match reads == mlx_rt::MappedReads::default() {
        true => format!("{:?}", pool.used()),
        false => format!(
            "{:?}; of {} experts taken into use {} were in the file cache ({:.1} %); {reads:?}",
            pool.used(),
            reads.checked,
            reads.cached,
            100.0 * reads.cached as f64 / reads.checked.max(1) as f64
        ),
    }
}

fn read_with(name: &str) -> mlx_rt::MappedReadWith {
    match name {
        "read" => mlx_rt::MappedReadWith::Read,
        "advise" => mlx_rt::MappedReadWith::Advise,
        "willneed" => mlx_rt::MappedReadWith::WillNeed,
        _ => panic!("--experts-read-with read|advise|willneed"),
    }
}

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
}

/// A file mapped whole to read (`PROT_READ`, `MAP_SHARED`), for [`read_bench`].
struct Whole(*mut c_void, usize);

impl Whole {
    fn of(path: &std::path::Path) -> Whole {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).expect("an experts' file");
        let len = file.metadata().expect("its length").len() as usize;
        let base = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
        assert_ne!(base as isize, -1, "{} not mapped", path.display());
        Whole(base, len)
    }
}

impl Drop for Whole {
    fn drop(&mut self) {
        unsafe { munmap(self.0, self.1) };
    }
}

/// `--experts-read-bench n`: how fast the first `n` experts' files of `--experts-dir` come into
/// the system's file cache, by each way of asking for them. Before each way the system is asked
/// to give the files up (`msync(MS_INVALIDATE)`), and how much it kept is printed; nothing of
/// the model is loaded and nothing is computed.
fn read_bench(dir: &std::path::Path, layers: usize) -> Result<()> {
    use mlx_rt::{MappedPool, MappedReadWith, MappedReading};
    let files: Vec<PathBuf> = (0..layers).map(|layer| dir.join(format!("layer-{layer}.rows"))).collect();
    let page = mlx_rt::page_size();
    let reading = |threads: usize, merged: bool, with: MappedReadWith| {
        Some(MappedReading { ahead: true, merged, threads, with, ..Default::default() })
    };
    let ways: Vec<(String, Option<MappedReading>)> = vec![
        ("page faults of a thread that touches every page".into(), None),
        ("read, a request a row, 1 thread".into(), reading(1, false, MappedReadWith::Read)),
        ("read, merged, 1 thread".into(), reading(1, true, MappedReadWith::Read)),
        ("read, a request a row, 4 threads".into(), reading(4, false, MappedReadWith::Read)),
        ("read, merged, 2 threads".into(), reading(2, true, MappedReadWith::Read)),
        ("read, merged, 4 threads".into(), reading(4, true, MappedReadWith::Read)),
        ("read, merged, 8 threads".into(), reading(8, true, MappedReadWith::Read)),
        ("read, merged, 16 threads".into(), reading(16, true, MappedReadWith::Read)),
        ("F_RDADVISE, merged, 1 thread".into(), reading(1, true, MappedReadWith::Advise)),
        ("F_RDADVISE, merged, 4 threads".into(), reading(4, true, MappedReadWith::Advise)),
        ("MADV_WILLNEED, merged, 1 thread".into(), reading(1, true, MappedReadWith::WillNeed)),
        ("MADV_WILLNEED, merged, 4 threads".into(), reading(4, true, MappedReadWith::WillNeed)),
    ];
    for (name, reading) in ways {
        for file in &files {
            let whole = Whole::of(file);
            // MS_INVALIDATE
            unsafe { msync(whole.0, whole.1, 2) };
        }
        let pool = MappedPool::new(u64::MAX);
        let tables: Vec<mlx_rt::MappedRows> = files.iter().map(|file| pool.open(file)).collect::<Result<_>>()?;
        let all: Vec<u32> = (0..tables[0].rows() as u32).collect();
        let total = tables.len() * all.len();
        let cached = |tables: &[mlx_rt::MappedRows]| -> Result<usize> {
            tables.iter().map(|rows| rows.cached(&all)).sum::<Result<usize>>()
        };
        let at = Instant::now();
        let before = cached(&tables)?;
        let looked = at.elapsed().as_secs_f64();
        let bytes = (total - before) * tables[0].row_bytes();
        let at = Instant::now();
        match reading {
            Some(reading) => {
                pool.set_reading(reading);
                for rows in &tables {
                    rows.bring(&all)?;
                }
            }
            None => {
                let mut sum = 0u64;
                for file in &files {
                    let whole = Whole::of(file);
                    for at in (0..whole.1).step_by(page) {
                        sum += unsafe { std::ptr::read_volatile((whole.0 as *const u8).add(at)) } as u64;
                    }
                }
                std::hint::black_box(sum);
            }
        }
        let returned = at.elapsed().as_secs_f64();
        let right_after = cached(&tables)?;
        // what was only asked for arrives later, or not at all
        let mut now = right_after;
        while now < total && at.elapsed().as_secs_f64() < returned + 5.0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
            now = cached(&tables)?;
        }
        let arrived = at.elapsed().as_secs_f64();
        println!(
            "{name}: {before} of {total} rows in the cache before ({:.1} ms to look them all up), \
             {:.0} MiB asked for, returned in {returned:.3} s with {right_after} rows in the cache, \
             {now} after {arrived:.3} s: {:.0} MiB/s",
            1e3 * looked,
            bytes as f64 / (1 << 20) as f64,
            bytes as f64 / (1 << 20) as f64 / if right_after == total { returned } else { arrived }
        );
        println!("  {:?}", pool.reads());
    }
    Ok(())
}

/// With the passes that stopped at each part: what each part adds to the one evaluation of a
/// pass, the median up to it less the median up to the part before, summed by part over the
/// layers.
fn added(names: &[&'static str], up_to: &mut [Vec<f64>], title: &str) {
    let median = |times: &mut Vec<f64>| -> Option<f64> {
        times.sort_by(f64::total_cmp);
        times.get(times.len() / 2).copied()
    };
    let mut parts = Parts::default();
    let (mut before, mut reached) = (0.0, 0);
    for (name, times) in names.iter().zip(up_to.iter_mut()) {
        if let Some(now) = median(times) {
            parts.add(name, now - before);
            before = now;
            reached += 1;
        }
    }
    println!("{reached} of {} parts were stopped at; the last evaluation is {:.2} ms", names.len(), 1e3 * before);
    parts.print(&format!("{title}, by what each part adds to one evaluation"), 1, before);
}

/// Probe: the process's memory as the system counts it (`proc_pid_rusage`, `RUSAGE_INFO_V4`).
mod probe {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }

    #[derive(Clone, Copy, Default)]
    pub struct Usage {
        pub footprint: u64,
        pub resident: u64,
        pub wired: u64,
        pub lifetime_max: u64,
        pub pageins: u64,
        pub disk_read: u64,
    }

    pub fn usage() -> Usage {
        // 16 bytes of uuid, then 35 counters
        let mut raw = [0u64; 2 + 35 + 4];
        unsafe { proc_pid_rusage(getpid(), 4, raw.as_mut_ptr()) };
        let at = |index: usize| raw[2 + index];
        Usage {
            footprint: at(7),
            resident: at(6),
            wired: at(5),
            lifetime_max: at(28),
            pageins: at(4),
            disk_read: at(16),
        }
    }

    static MAX: AtomicU64 = AtomicU64::new(0);
    static STARTED: OnceLock<std::time::Instant> = OnceLock::new();

    /// Starts the thread that samples the footprint every millisecond.
    pub fn start() {
        STARTED.get_or_init(|| {
            std::thread::spawn(|| loop {
                MAX.fetch_max(usage().footprint, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(1));
            });
            std::time::Instant::now()
        });
    }

    /// The highest footprint sampled since the last call, and now.
    pub fn take_max() -> u64 {
        let now = usage().footprint;
        MAX.swap(now, Ordering::Relaxed).max(now)
    }

    thread_local! {
        static LAST: std::cell::Cell<Usage> = const { std::cell::Cell::new(Usage { footprint: 0, resident: 0, wired: 0, lifetime_max: 0, pageins: 0, disk_read: 0 }) };
    }

    /// A line of the counters at the end of a phase.
    pub fn phase(name: &str) {
        let _ = mlx_rt::synchronize();
        let max = take_max();
        let now = usage();
        let last = LAST.with(|last| last.replace(now));
        let gb = |bytes: u64| bytes as f64 / 1e9;
        let mlx = |get: fn() -> mlx_rt::Result<usize>| get().unwrap_or(0) as f64 / 1e9;
        println!(
            "PHASE {name}: t={:.3} footprint={:.3} phase_max={:.3} lifetime_max={:.3} resident={:.3} wired={:.3} \
             mlx_active={:.3} mlx_cache={:.3} mlx_peak={:.3} pageins+={} disk_read+={:.3}",
            STARTED.get().map_or(0.0, |at| at.elapsed().as_secs_f64()),
            gb(now.footprint),
            gb(max),
            gb(now.lifetime_max),
            gb(now.resident),
            gb(now.wired),
            mlx(mlx_rt::memory::active),
            mlx(mlx_rt::memory::cache),
            mlx(mlx_rt::memory::peak),
            now.pageins - last.pageins,
            gb(now.disk_read - last.disk_read),
        );
    }

    /// `footprint` and `vmmap --summary` of this process, printed.
    pub fn snap(name: &str) {
        let pid = unsafe { getpid() }.to_string();
        for (tool, args) in [("/usr/bin/footprint", vec![pid.as_str()]), ("/usr/bin/vmmap", vec!["--summary", pid.as_str()])] {
            match std::process::Command::new(tool).args(&args).output() {
                Ok(out) => println!("SNAP {name} {tool}:\n{}\nSNAP-END", String::from_utf8_lossy(&out.stdout)),
                Err(error) => println!("SNAP {name} {tool}: {error}"),
            }
        }
    }

    pub fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
        bytes.fold(0xcbf29ce484222325u64, |hash, byte| (hash ^ byte as u64).wrapping_mul(0x100000001b3))
    }
}

/// Probe, `--cold`: every expert in use is let go, the system is asked to give up the files'
/// pages (`msync(MS_INVALIDATE)`), and how many experts it kept is printed.
fn make_cold(pool: &mlx_rt::MappedPool, dir: &std::path::Path, layers: usize) -> Result<()> {
    let files: Vec<PathBuf> = (0..layers).map(|layer| dir.join(format!("layer-{layer}.rows"))).collect();
    let limit = pool.limit();
    let extra = pool.open(&files[0])?;
    pool.set_limit(0);
    extra.row(0)?;
    pool.set_limit(limit);
    mlx_rt::synchronize()?;
    memory::clear_cache()?;
    let count = |files: &[PathBuf]| -> Result<(usize, usize)> {
        let other = mlx_rt::MappedPool::new(u64::MAX);
        let (mut cached, mut total) = (0, 0);
        for file in files {
            let rows = other.open(file)?;
            let all: Vec<u32> = (0..rows.rows() as u32).collect();
            cached += rows.cached(&all)?;
            total += all.len();
        }
        Ok((cached, total))
    };
    let before = count(&files)?;
    for file in &files {
        let whole = Whole::of(file);
        unsafe { msync(whole.0, whole.1, 2) };
    }
    let after = count(&files)?;
    println!("COLD: of {} experts {} were in the file cache, {} after the files were given up", before.1, before.0, after.0);
    Ok(())
}

fn main() -> Result<()> {
    probe::start();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.iter().position(|arg| arg == name).and_then(|at| args.get(at + 1)).cloned();
    let number =
        |name: &str, default: usize| value(name).map(|text| text.parse().expect("a number")).unwrap_or(default);
    let dir = PathBuf::from(value("--model").expect("--model <directory>"));
    let (count, chunk, steps) = (number("--tokens", 2048), number("--chunk", 2048), number("--steps", 64));
    let profile = args.iter().any(|arg| arg == "--profile");
    let prefix = args.iter().any(|arg| arg == "--prefix");
    let shared = args.iter().any(|arg| arg == "--shared");
    let same = args.iter().any(|arg| arg == "--same");
    let head = args.iter().any(|arg| arg == "--mtp");
    let rows = number("--rows", 1).max(1);
    let guesses = number("--guesses", 7);
    let mut tables = TableOptions::default();
    tables.cache_rows = number("--table-cache-rows", tables.cache_rows);
    tables.records = value("--table-records").map(PathBuf::from);

    if args.iter().any(|arg| arg == "--cold-model") {
        // probe: the system is asked to give up the checkpoint's pages before it is opened
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("the model's directory")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|extension| extension == "safetensors"))
            .collect();
        files.sort();
        for file in &files {
            let whole = Whole::of(file);
            unsafe { msync(whole.0, whole.1, 2) };
        }
        println!("COLD-MODEL: {} files given up", files.len());
    }
    let start = Instant::now();
    probe::phase("start");
    let Checkpoint { config, params, .. } = Checkpoint::open(&dir)?;
    let mut config = Config::from_json(&config)?;
    config.experts_sorted_from = number("--sorted-from", config.experts_sorted_from as usize) as i32;
    config.experts_stacked_upto = number("--stacked-upto", config.experts_stacked_upto as usize) as i32;
    config.experts_tiles = !args.iter().any(|arg| arg == "--no-tiles");
    config.step_kernels_mixed = !args.iter().any(|arg| arg == "--no-step-mixed");
    config.experts_tiles_from = number("--tiles-from", config.experts_tiles_from as usize) as i32;
    config.step_kernels_upto = number("--step-kernels-upto", config.step_kernels_upto as usize) as i32;
    config.step_fused_upto = number("--step-fused-upto", config.step_fused_upto as usize) as i32;
    config.step_sent_every = number("--sent-every", config.step_sent_every as usize) as i32;
    // with `--experts-dir`: the picked experts in the slots of stacks, as the file's pages
    // (`--experts-slots`) or as copies of them (`--experts-slots-copied`)
    config.experts_slots_copied = args.iter().any(|arg| arg == "--experts-slots-copied");
    config.experts_slots = config.experts_slots_copied || args.iter().any(|arg| arg == "--experts-slots");
    // `--experts-slots-from n`: slots for the passes of `n` tokens or more only
    if let Some(from) = value("--experts-slots-from") {
        config.experts_slots = true;
        config.experts_slots_from = from.parse().expect("a number of tokens");
    }
    // the experts that are not in the system's file cache are read into it before they are
    // computed, as the configuration has it; `--experts-read-none`: left to their page faults;
    // `--experts-read-ahead`: read by a request an expert, into memory that is dropped
    if args.iter().any(|arg| arg == "--experts-read-none") {
        config.experts_reading = mlx_rt::MappedReading::default();
    }
    if args.iter().any(|arg| arg == "--experts-read-ahead") {
        config.experts_reading = mlx_rt::MappedReading { ahead: true, ..Default::default() };
    }
    // `--experts-read-taken`: the experts in use already are not looked up and read with those
    // being taken into use
    if args.iter().any(|arg| arg == "--experts-read-taken") {
        config.experts_reading.in_use = false;
    }
    // `--experts-count`: the experts taken into use are looked up in the file cache and counted
    config.experts_reading.count = args.iter().any(|arg| arg == "--experts-count");
    // `--experts-read-threads n`: by requests that take neighbouring experts together, on `n`
    // threads; `--experts-read-unmerged` leaves a request an expert
    if let Some(threads) = value("--experts-read-threads") {
        config.experts_reading.ahead = true;
        config.experts_reading.merged = !args.iter().any(|arg| arg == "--experts-read-unmerged");
        config.experts_reading.threads = threads.parse().expect("a number of threads");
    }
    // `--experts-slots-cached share`: slots for the passes with that share of their experts in
    // the file cache only
    if let Some(share) = value("--experts-slots-cached") {
        config.experts_slots_cached = share.parse().expect("a share from 0 to 1");
    }
    // `--experts-overlap`: one expert after the other, those in the file cache are computed
    // while the others are read
    config.experts_overlap = args.iter().any(|arg| arg == "--experts-overlap");
    // `--experts-apart`: a step's experts each with products of its own
    config.experts_together = !args.iter().any(|arg| arg == "--experts-apart");
    // `--experts-ahead p`: the experts the next layer is that likely to pick are read ahead of
    // it, those no thread got to within `--experts-ahead-ms` dropped
    if let Some(from) = value("--experts-ahead") {
        config.experts_ahead = from.parse().expect("a probability from 0 to 1");
    }
    config.experts_ahead_within_ms = number("--experts-ahead-ms", config.experts_ahead_within_ms as usize) as u32;
    // without `--experts-gb`: `--experts-no-limit` leaves the experts without a limit whatever
    // the machine, and `--experts-memory-gb` has the limit chosen as on a machine of that memory
    if args.iter().any(|arg| arg == "--experts-no-limit") {
        config.experts_memory = u64::MAX;
    } else if let Some(gb) = value("--experts-memory-gb") {
        config.experts_memory = (gb.parse::<f64>().expect("a number of GB") * (1u64 << 30) as f64) as u64;
    }
    if let Some(with) = value("--experts-read-with") {
        config.experts_reading.with = read_with(&with);
    }
    if let (Some(dir), Some(layers)) = (value("--experts-dir"), value("--experts-read-bench")) {
        return read_bench(&PathBuf::from(dir), layers.parse().expect("a number of layers"));
    }
    config.embedding_in_files = args.iter().any(|arg| arg == "--embed-files");
    let snap = args.iter().any(|arg| arg == "--snap");
    let cold = args.iter().any(|arg| arg == "--cold");
    let clear_chunks = args.iter().any(|arg| arg == "--clear-chunks");
    let again = number("--again", 0);
    // the experts left in files of this directory and read where they lie, at most `--experts-gb`
    // of them in use
    let experts = value("--experts-dir").map(|dir| mlx_rt_models::qwen4::ExpertFiles {
        dir: PathBuf::from(dir),
        // no limit unless one is given: the product is infinite then, and `u64::MAX` as an integer
        limit: (value("--experts-gb").map_or(f64::INFINITY, |gb| gb.parse::<f64>().expect("a number of GB"))
            * (1u64 << 30) as f64) as u64,
    });
    let trace = args.iter().any(|arg| arg == "--trace");
    let mut model =
        Model::load_mapped(&config, &params, &StoredArrays::from_dir(&dir)?, head, &tables, experts.as_ref())?;
    if let Some(file) = value("--write-table-records") {
        let at = Instant::now();
        model.write_table_records(&PathBuf::from(&file))?;
        println!("the table's rows written to {file} in {:.1} s", at.elapsed().as_secs_f64());
        return Ok(());
    }
    probe::phase("built");
    params.finish()?;
    model.eval()?;
    probe::phase("loaded");
    if snap {
        probe::snap("loaded");
    }
    if let Some(after) = value("--after-load") {
        for what in after.split(',') {
            match what {
                "clear" => memory::clear_cache()?,
                "cache0" => drop(memory::set_cache_limit(0)?),
                "sleep" => std::thread::sleep(std::time::Duration::from_secs(2)),
                other => match other.strip_prefix("cache=").map(|mb| mb.parse::<usize>().expect("MB")) {
                    Some(mb) => drop(memory::set_cache_limit(mb << 20)?),
                    None => panic!("--after-load {other}"),
                },
            }
            probe::phase(&format!("after-load:{what}"));
        }
        if snap {
            probe::snap("after-load");
        }
    }
    let drafting = match value("--draft") {
        Some(draft) => {
            let bits = value("--draft-bits").map(|bits| bits.parse().expect("a number of bits"));
            let (layers, hidden, vocabulary) = (config.layers, config.hidden_size, config.vocab_size);
            let draft = Dflash::load_packed(&PathBuf::from(draft), layers, hidden, vocabulary, model.dtype, bits)?;
            println!("the draft model: {:.2} GB of weights in memory", memory::held(&draft)? as f64 / 1e9);
            model.set_draft(draft);
            model.warm_draft()?;
            true
        }
        None => false,
    };
    println!(
        "loaded in {:.2} s: {:.2} GB of weights in memory, {:.2} GB of table in the files",
        start.elapsed().as_secs_f64(),
        memory::held(&model)? as f64 / 1e9,
        model.table_bytes() as f64 / 1e9
    );
    if let Some(pool) = &model.experts_pool {
        match pool.limit() {
            u64::MAX => println!("the experts in files: no limit"),
            limit => println!("the experts in files: at most {:.2} GiB in use", limit as f64 / (1u64 << 30) as f64),
        }
    }

    let ids: Vec<u32> = match value("--ids") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|e| mlx_rt::Error::new(format!("{path}: {e}")))?;
            let list: Vec<u32> = serde_json::from_str(&text).map_err(|e| mlx_rt::Error::new(format!("{path}: {e}")))?;
            list.iter().copied().cycle().take(count).collect()
        }
        None => (0..count as u64).map(|i| ((i * 2654435761 + 97) % 200_000) as u32).collect(),
    };
    let blocks = ((count + steps * rows) * (again + 1)).div_ceil(BLOCK as usize) as u32 + 2;
    let detail = args.iter().any(|arg| arg == "--detail");
    let restore = args.iter().any(|arg| arg == "--restore");
    let new = |blocks: u32| -> Result<Sequence> {
        let cache = PagedCache::new(model.served_layers(), BLOCK, blocks, 1)?;
        Ok(Sequence { cache, table: Vec::new(), tokens: Vec::new(), detail, head, restore })
    };
    let mut sequence = new(blocks)?;

    // a first pass of each shape compiles its kernels: not timed. A second chunk, where the
    // prompt has one, is the first whose attention selects. Not with `--no-warm`, where the
    // timed prompt is the first thing the process computes.
    if !args.iter().any(|arg| arg == "--no-warm") {
        let first = chunk.min(count);
        let second = chunk.min(count - first);
        let mut warm = new((first + second + rows).div_ceil(BLOCK as usize) as u32 + 2)?;
        warm.read(&model, &ids[..first], false, Timing::Whole)?;
        if second > 0 {
            warm.read(&model, &ids[first..first + second], false, Timing::Whole)?;
        }
        warm.read(&model, &ids[..rows], true, Timing::Whole)?;
    }
    // the tokens the model picks after the prompt, one at a time: what the steps of several
    // tokens read
    let mut picked: Vec<u32> = Vec::new();
    if rows > 1 && !same {
        let mut first = new(blocks)?;
        let mut logits = None;
        for tokens in ids.chunks(chunk) {
            logits = Some(first.read(&model, tokens, false, Timing::Whole)?);
        }
        let mut logits = logits.expect("a prompt");
        for _ in 0..steps * rows + 1 {
            let token = logits.argmax(Some(-1), false)?.astype(Dtype::Uint32)?.reshape(&[])?.item::<u32>()?;
            picked.push(token);
            logits = first.read(&model, &[token], true, Timing::Whole)?;
        }
    }
    probe::phase("warmed");
    memory::clear_cache()?;
    memory::reset_peak()?;
    probe::phase("warmed-cleared");
    if cold {
        let pool = model.experts_pool.as_ref().expect("--cold needs --experts-dir");
        make_cold(pool, &PathBuf::from(value("--experts-dir").expect("--experts-dir")), config.layers as usize)?;
        probe::phase("cold");
    }

    // `--prefix-prompt n`: the prompt read `n` times, each on a sequence of its own, its last
    // chunk built whole and evaluated up to one of its parts, the passes taking the parts in turn
    if let Some(passes) = value("--prefix-prompt") {
        let passes: usize = passes.parse().expect("a number of passes");
        let mut names: Vec<&'static str> = Vec::new();
        let mut up_to: Vec<Vec<f64>> = Vec::new();
        let chunks: Vec<&[u32]> = ids.chunks(chunk).collect();
        for pass in 0..passes {
            let mut sequence = new(blocks)?;
            sequence.detail = detail;
            let mut seen = (Vec::new(), 0.0);
            for (i, tokens) in chunks.iter().enumerate() {
                let timing = match i + 1 == chunks.len() {
                    true => Timing::Prefix { cut: pass, seen: &mut seen },
                    false => Timing::Whole,
                };
                sequence.read(&model, tokens, false, timing)?;
            }
            up_to.resize(seen.0.len(), Vec::new());
            up_to[pass % seen.0.len()].push(seen.1);
            names = seen.0;
        }
        added(&names, &mut up_to, &format!("the last chunk ({} tokens)", chunks.last().map_or(0, |c| c.len())));
        return Ok(());
    }
    let start = Instant::now();
    if args.iter().any(|arg| arg == "--read-ahead") {
        model.read_ahead(&ids, 0);
    }
    let mut logits = None;
    let mut chunk_parts = Parts::default();
    let chunks: Vec<&[u32]> = ids.chunks(chunk).collect();
    let mut last_chunk = 0.0;
    for (i, tokens) in chunks.iter().enumerate() {
        mlx_rt::synchronize()?;
        let active_before = memory::active()?;
        memory::reset_peak()?;
        probe::take_max();
        let at = Instant::now();
        let last = i + 1 == chunks.len();
        let timing = match profile && last {
            true => Timing::Parts(&mut chunk_parts),
            false => Timing::Whole,
        };
        logits = Some(sequence.read(&model, tokens, false, timing)?);
        last_chunk = at.elapsed().as_secs_f64();
        println!("chunk {i}: {} tokens at {} in {:.3} s", tokens.len(), i * chunk, last_chunk);
        mlx_rt::synchronize()?;
        let footprint_max = probe::take_max();
        println!(
            "CHUNKMEM {i} tokens={} context={} active_before={} active_after={} mlx_peak={} footprint_max={} footprint={} seconds={:.4}",
            tokens.len(),
            i * chunk + tokens.len(),
            active_before,
            memory::active()?,
            memory::peak()?,
            footprint_max,
            probe::usage().footprint,
            last_chunk
        );
        if clear_chunks {
            // as the batcher does after a step that reads prompts
            memory::clear_cache()?;
        }
    }
    let prompt = start.elapsed().as_secs_f64();
    println!("prompt: {count} tokens in {prompt:.3} s, {:.0} tokens/s", count as f64 / prompt);
    probe::phase("prompt");
    if snap {
        probe::snap("prompt");
    }
    memory::reset_peak()?;
    if let Some(pool) = &model.experts_pool {
        println!("experts in files after the prompt: {}", in_files(pool));
    }

    let mut logits = logits.expect("a prompt");
    let mut times = Vec::with_capacity(steps);
    let mut draft_times = Vec::with_capacity(steps);
    let mut step_parts = Parts::default();
    let draft_parts = Rc::new(RefCell::new(Parts::default()));
    // with `--prefix`: the names of a step's parts, and per part the seconds of the steps that
    // stopped there
    let mut names: Vec<&'static str> = Vec::new();
    let mut up_to: Vec<Vec<f64>> = Vec::new();
    // with `--shared`: per step and layer, the different experts picked; and the steps whose
    // last row picked another token than the pass of one token at a time
    let mut different = Picked::default();
    let mut apart = 0;
    let mut traced: Vec<(u32, f32, f32)> = Vec::new();
    let mut taken: Vec<u32> = Vec::new();
    {
        let last = logits.shape()[0] - 1;
        let scores: Vec<f32> = logits.at(0, last)?.astype(Dtype::Float32)?.reshape(&[-1])?.to_vec()?;
        println!("LOGITS after the prompt: {:016x}", probe::fnv(scores.iter().flat_map(|score| score.to_le_bytes())));
    }
    for step in 0..steps {
        let at = Instant::now();
        let last = logits.shape()[0] - 1;
        let token = logits.at(0, last)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)?.reshape(&[])?.item::<u32>()?;
        taken.push(token);
        if trace {
            // the token picked, its logit, and how far the next one is below it
            let top = logits.at(0, last)?.astype(Dtype::Float32)?.reshape(&[-1])?.sort(-1)?;
            let count = top.shape()[0];
            let best: Vec<f32> = top.slice_axis(0, count - 2, count, 1)?.to_vec()?;
            traced.push((token, best[1], best[1] - best[0]));
        }
        let tokens = match picked.get(step * rows..(step + 1) * rows) {
            Some(tokens) => {
                apart += usize::from(tokens[0] != token);
                tokens.to_vec()
            }
            None => vec![token; rows],
        };
        let mut seen = (Vec::new(), 0.0);
        // with a draft model, a profile is of the draft's parts: the step is one evaluation,
        // which keeps what the draft reads
        let timing = match (shared, prefix, profile && !drafting) {
            (true, _, _) => Timing::Shared(&mut different),
            (false, true, _) => Timing::Prefix { cut: step, seen: &mut seen },
            (false, false, true) => Timing::Parts(&mut step_parts),
            (false, false, false) => Timing::Whole,
        };
        logits = sequence.read(&model, &tokens, true, timing)?;
        times.push(at.elapsed().as_secs_f64());
        if drafting {
            // a guess after what the step read, as before the next step
            let at = Instant::now();
            let mut tokens = sequence.tokens.clone();
            let last = logits.shape()[0] - 1;
            let next = logits.at(0, last)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)?.reshape(&[])?;
            tokens.push(next.item::<u32>()?);
            if profile {
                // the draft's parts, each evaluated on its own
                let (seen, clock) = (draft_parts.clone(), Rc::new(Cell::new(Instant::now())));
                mlx_rt_models::profile::set(Some(Box::new(move |name, built| {
                    built.eval()?;
                    let now = Instant::now();
                    seen.borrow_mut().add(name, (now - clock.get()).as_secs_f64());
                    clock.set(now);
                    Ok(())
                })));
            }
            let guess = model.draft(&[Drafted { slot: 0, tokens: &tokens, most: guesses, first: None }], &mut greedy);
            mlx_rt_models::profile::set(None);
            draft_times.push((at.elapsed().as_secs_f64(), guess?[0].len()));
        }
        if prefix {
            up_to.resize(seen.0.len(), Vec::new());
            up_to[step % seen.0.len()].push(seen.1);
            names = seen.0;
        }
    }
    println!("TOKENS {:016x} {:?}", probe::fnv(taken.iter().flat_map(|token| token.to_le_bytes())), taken);
    println!("decode: {} steps in {:.3} s, {:.2} steps/s mean", times.len(), times.iter().sum::<f64>(), times.len() as f64 / times.iter().sum::<f64>().max(1e-9));
    probe::phase("decoded");
    mlx_rt_models::qwen4::mapped::probe_flush();
    if again > 0 {
        let early: Vec<String> = times.iter().take(4).map(|time| format!("{:.2}", 1e3 * time)).collect();
        println!("decode: the first steps {} ms", early.join(" "));
    }
    times.sort_by(f64::total_cmp);
    if let Some(median) = times.get(times.len() / 2) {
        println!(
            "decode: median step {:.2} ms ({:.1} steps/s) of {rows} tokens, fastest {:.2} ms, slowest {:.2} ms, 19 in 20 within {:.2} ms",
            1e3 * median,
            1.0 / median,
            1e3 * times[0],
            1e3 * times[times.len() - 1],
            1e3 * times[(times.len() * 95 / 100).min(times.len() - 1)]
        );
    }
    if trace {
        for (step, (token, logit, margin)) in traced.iter().enumerate() {
            println!("step {step}: token {token} logit {logit:.3} margin {margin:.3}");
        }
    }
    if let Some(pool) = &model.experts_pool {
        println!("experts in files: {}", in_files(pool));
    }
    // `--again n`: the prompt once more after what was generated, then the steps, `n` times, on
    // the same sequence: what going from steps to a prompt and back costs
    for round in 1..=again {
        let at = Instant::now();
        let mut first = Vec::new();
        for tokens in ids.chunks(chunk) {
            let chunk_at = Instant::now();
            logits = sequence.read(&model, tokens, false, Timing::Whole)?;
            first.push(chunk_at.elapsed().as_secs_f64());
        }
        let prompt = at.elapsed().as_secs_f64();
        println!(
            "round {round} prompt: {count} tokens in {prompt:.3} s, {:.0} tokens/s, the first chunk in {:.3} s",
            count as f64 / prompt,
            first[0]
        );
        let mut times = Vec::with_capacity(steps);
        for _ in 0..steps {
            let at = Instant::now();
            let last = logits.shape()[0] - 1;
            let token =
                logits.at(0, last)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)?.reshape(&[])?.item::<u32>()?;
            logits = sequence.read(&model, &[token], true, Timing::Whole)?;
            times.push(at.elapsed().as_secs_f64());
        }
        let early: Vec<String> = times.iter().take(4).map(|time| format!("{:.2}", 1e3 * time)).collect();
        times.sort_by(f64::total_cmp);
        if let Some(median) = times.get(times.len() / 2) {
            println!(
                "round {round} decode: median step {:.2} ms, slowest {:.2} ms, the first steps {} ms",
                1e3 * median,
                1e3 * times[times.len() - 1],
                early.join(" ")
            );
        }
        if let Some(pool) = &model.experts_pool {
            println!("round {round} experts in files: {}", in_files(pool));
        }
    }
    if !picked.is_empty() {
        println!("{apart} of {steps} steps began with another token than the pass of one token at a time picked");
    }
    if !different.different.is_empty() {
        let pairs = rows * config.experts_per_token as usize;
        let mean = different.different.iter().sum::<usize>() as f64 / different.different.len() as f64;
        println!(
            "experts: a layer's {pairs} picks of a step are {mean:.1} different experts on average ({:.0} % of them)",
            100.0 * mean / pairs as f64
        );
        println!(
            "experts: of the experts a layer picks in a step, {:.1} % it picked in the step before",
            100.0 * different.again as f64 / different.of.max(1) as f64
        );
    }
    draft_times.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((median, guessed)) = draft_times.get(draft_times.len() / 2) {
        println!(
            "draft: median {:.2} ms for {guessed} tokens, fastest {:.2} ms, slowest {:.2} ms",
            1e3 * median,
            1e3 * draft_times[0].0,
            1e3 * draft_times[draft_times.len() - 1].0
        );
    }
    if profile && drafting {
        let mean = draft_times.iter().map(|time| time.0).sum::<f64>() / steps.max(1) as f64;
        draft_parts.borrow().print("a draft", steps.max(1), mean);
    } else if profile {
        chunk_parts.print(&format!("the last chunk ({} tokens)", chunks.last().map_or(0, |c| c.len())), 1, last_chunk);
        step_parts.print("a decode step", steps.max(1), times.iter().sum::<f64>() / steps.max(1) as f64);
    }
    if prefix && !names.is_empty() {
        added(&names, &mut up_to, "a decode step");
    }
    for (table, used) in model.table_cache_use().iter().enumerate() {
        let asked = (used.hits + used.misses).max(1);
        println!(
            "table {table}: {} rows asked for, {:.1} % from the row cache ({} rows fit, {:.0} MiB when full)",
            used.hits + used.misses,
            100.0 * used.hits as f64 / asked as f64,
            used.rows,
            used.bytes as f64 / (1 << 20) as f64
        );
    }
    println!(
        "memory: {:.2} GB active, {:.2} GB at the peak since the prompt began, {:.2} GB in MLX's buffer cache",
        memory::active()? as f64 / 1e9,
        memory::peak()? as f64 / 1e9,
        memory::cache()? as f64 / 1e9
    );
    probe::phase("end");
    Ok(())
}
