//! Memory held on purpose, under one limit: weights, KV pools, state pools, cached prefixes.
//!
//! MLX's own limits are one for the process (see [`memory`](crate::memory)); a budget is an account
//! of what the program's parts hold and are willing to give back, so that one part can ask the
//! others to make room instead of the process running out.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use crate::error::{Error, Result};
use crate::wait::{Wait, Waker};

/// What a holder gives back, from the cheapest to the dearest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Memory nobody uses now: cached blocks of prefixes no running sequence holds
    Cached,
    /// Blocks written to the disk tier first, then dropped: found again there later
    Disk,
    /// Running work, stopped and done again later: sequences of the lowest priority, the latest
    /// first, put back in their waiting line
    Preempt,
}

/// A holder of memory that can give some back when asked.
///
/// Asking is cooperative: [`Reclaim::reclaim`] is called on whatever thread asks, and the holder
/// frees the memory at its next chance (a batcher at its next step, on its worker, since arrays
/// are not `Send`), then says what it holds now with [`Account::set`].
pub trait Reclaim: Send + Sync {
    /// How many bytes the holder could give back at `level`, beyond the cheaper levels.
    fn reclaimable(&self, level: Level) -> usize;

    /// Asks for about `bytes` back at `level`.
    fn reclaim(&self, bytes: usize, level: Level);
}

/// How short of memory the system says it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pressure {
    Normal,
    /// Cached memory goes down to the low-water mark
    Warning,
    /// As for a warning, and the limit comes down to the low-water mark: running work of the
    /// lowest priority is preempted to get there
    Critical,
}

/// A limit on the memory held by the parts of a program that register with it. `Send`, `Sync`
/// and `Clone`; clones are the same budget.
///
/// Each part holds an [`Account`] and says what it holds; a part that wants more asks with
/// [`Account::request`], which grants it at once if the total stays under the limit, and otherwise
/// asks the other parts to give back what they can ([`Reclaim`]), cheapest first, and tells the
/// asker to wait, or refuses when all they could give back would not make the room. Among the
/// parts that give back at one level, those of a lower order ([`Account::with_order`]) are asked
/// first. The system's memory pressure ([`MemoryBudget::watch_system_pressure`]) lowers
/// what is kept: on a warning, cached memory goes down to the low-water mark; on critical, the
/// limit itself does.
#[derive(Clone)]
pub struct MemoryBudget {
    inner: Arc<Inner>,
}

struct Inner {
    state: Mutex<State>,
}

struct State {
    /// The limit as given
    configured: usize,
    /// The limit now: lower under critical pressure
    limit: usize,
    low_water: usize,
    pressure: Pressure,
    accounts: HashMap<u64, Holder>,
    next: u64,
    /// Woken whenever an account holds less
    waiters: Vec<Waker>,
}

struct Holder {
    name: String,
    held: usize,
    /// Asked before the holders of a higher order at one level
    order: u8,
    reclaim: Option<Arc<dyn Reclaim>>,
}

impl State {
    fn held(&self) -> usize {
        self.accounts.values().map(|a| a.held).sum()
    }

    /// What the accounts other than `except` would still hold once they had given back all they
    /// can up to `up_to`.
    fn kept_by_others(&self, except: u64, up_to: Level) -> usize {
        self.accounts
            .iter()
            .filter(|(&id, _)| id != except)
            .map(|(_, holder)| {
                let back: usize = match &holder.reclaim {
                    Some(reclaim) => [Level::Cached, Level::Disk, Level::Preempt]
                        .into_iter()
                        .filter(|&level| level <= up_to)
                        .map(|level| reclaim.reclaimable(level))
                        .sum(),
                    None => 0,
                };
                holder.held.saturating_sub(back)
            })
            .sum()
    }
}

impl std::fmt::Debug for MemoryBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.inner.lock();
        let mut holders: Vec<(&str, usize)> = state.accounts.values().map(|a| (a.name.as_str(), a.held)).collect();
        holders.sort();
        f.debug_struct("MemoryBudget")
            .field("limit", &state.limit)
            .field("low_water", &state.low_water)
            .field("pressure", &state.pressure)
            .field("holders", &holders)
            .finish()
    }
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What [`Account::request`] gives.
#[derive(Debug)]
pub enum Grant {
    /// The bytes are counted to the account
    Granted,
    /// Not now: the other holders were asked to give memory back, and `wait` is woken when one
    /// does (or the account's own [`MemoryBudget`] limit rises)
    Wait(Wait),
    /// Not under this limit: with all the other holders could give back, up to the level asked
    /// for, the bytes would still not fit under the limit the budget was given. Nobody was asked
    /// for anything, and waiting is of no use: the asker lets go of memory of its own and asks
    /// again, or goes without.
    Refused,
}

impl MemoryBudget {
    /// A budget of `limit` bytes, with a low-water mark of three quarters of it.
    pub fn new(limit: usize) -> MemoryBudget {
        let state = State {
            configured: limit,
            limit,
            low_water: limit / 4 * 3,
            pressure: Pressure::Normal,
            accounts: HashMap::new(),
            next: 0,
            waiters: Vec::new(),
        };
        MemoryBudget { inner: Arc::new(Inner { state: Mutex::new(state) }) }
    }

    /// The same with a low-water mark of `bytes`: what cached memory goes down to under a
    /// warning, and the limit under critical pressure.
    pub fn with_low_water(self, bytes: usize) -> MemoryBudget {
        {
            let mut state = self.inner.lock();
            state.low_water = bytes.min(state.configured);
        }
        self
    }

    /// The limit now.
    pub fn limit(&self) -> usize {
        self.inner.lock().limit
    }

    /// Changes the limit to `limit` bytes; the low-water mark keeps its share of it.
    ///
    /// Lowered below what is held, every holder is asked for its cached memory beyond the new
    /// limit; nothing running is preempted, and work that asks for more than the new limit leaves
    /// it is refused when it asks. Raised, whoever waits for memory is woken.
    pub fn set_limit(&self, limit: usize) {
        let (asks, wake) = {
            let mut state = self.inner.lock();
            let before = state.configured;
            if before > 0 {
                state.low_water = (state.low_water as u128 * limit as u128 / before as u128) as usize;
            }
            state.low_water = state.low_water.min(limit);
            state.configured = limit;
            state.limit = match state.pressure {
                Pressure::Critical => state.low_water,
                _ => limit,
            };
            let over = state.held().saturating_sub(state.limit);
            let asks = plan(&state, over, None, Level::Cached);
            let wake = match limit > before {
                true => std::mem::take(&mut state.waiters),
                false => Vec::new(),
            };
            (asks, wake)
        };
        for (reclaim, bytes, level) in asks {
            reclaim.reclaim(bytes, level);
        }
        for waker in wake {
            waker.wake();
        }
    }

    pub fn low_water(&self) -> usize {
        self.inner.lock().low_water
    }

    /// What every account holds together.
    pub fn held(&self) -> usize {
        self.inner.lock().held()
    }

    pub fn pressure(&self) -> Pressure {
        self.inner.lock().pressure
    }

    /// An account for memory that cannot be given back, such as a model's weights.
    pub fn account(&self, name: &str) -> Account {
        self.open(name, None)
    }

    /// An account for memory that `reclaim` can give back when asked.
    pub fn account_with(&self, name: &str, reclaim: Arc<dyn Reclaim>) -> Account {
        self.open(name, Some(reclaim))
    }

    fn open(&self, name: &str, reclaim: Option<Arc<dyn Reclaim>>) -> Account {
        let mut state = self.inner.lock();
        let id = state.next;
        state.next += 1;
        state.accounts.insert(id, Holder { name: name.to_string(), held: 0, order: 0, reclaim });
        Account { budget: self.inner.clone(), id }
    }

    /// Sets the pressure, as the system reports it: what [`MemoryBudget::watch_system_pressure`]
    /// calls. A warning asks every holder for its cached memory beyond the low-water mark;
    /// critical lowers the limit to the low-water mark and asks for what is above it, preempting
    /// if need be; back to normal restores the limit.
    pub fn set_pressure(&self, pressure: Pressure) {
        let (asks, wake) = {
            let mut state = self.inner.lock();
            state.pressure = pressure;
            state.limit = match pressure {
                Pressure::Critical => state.low_water,
                _ => state.configured,
            };
            let held = state.held();
            let asks = match pressure {
                Pressure::Normal => Vec::new(),
                Pressure::Warning => plan(&state, held.saturating_sub(state.low_water), None, Level::Cached),
                Pressure::Critical => plan(&state, held.saturating_sub(state.low_water), None, Level::Preempt),
            };
            let wake = match pressure {
                Pressure::Normal => std::mem::take(&mut state.waiters),
                _ => Vec::new(),
            };
            (asks, wake)
        };
        for (reclaim, bytes, level) in asks {
            reclaim.reclaim(bytes, level);
        }
        for waker in wake {
            waker.wake();
        }
    }

    /// Follows the system's memory pressure (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, which needs no
    /// privilege) with [`MemoryBudget::set_pressure`], until the returned watch is dropped.
    pub fn watch_system_pressure(&self) -> Result<PressureWatch> {
        PressureWatch::start(Arc::downgrade(&self.inner))
    }
}

/// Who to ask for how much at which level, to get `bytes` back: cheapest level first, then
/// across holders, those of the lowest order first and of one order in the order their accounts
/// were opened. `except` is the asker's own account.
fn plan(state: &State, bytes: usize, except: Option<u64>, up_to: Level) -> Vec<(Arc<dyn Reclaim>, usize, Level)> {
    let mut asks = Vec::new();
    let mut left = bytes;
    let mut holders: Vec<(&u64, &Holder)> = state.accounts.iter().collect();
    holders.sort_by_key(|&(&id, holder)| (holder.order, id));
    for level in [Level::Cached, Level::Disk, Level::Preempt] {
        if left == 0 || level > up_to {
            break;
        }
        for &(&id, holder) in &holders {
            if Some(id) == except || left == 0 {
                continue;
            }
            if let Some(reclaim) = &holder.reclaim {
                let can = reclaim.reclaimable(level).min(left);
                if can > 0 {
                    asks.push((reclaim.clone(), can, level));
                    left -= can;
                }
            }
        }
    }
    asks
}

/// One holder's part of a [`MemoryBudget`]. `Send` and `Sync`; dropping it gives its bytes back.
pub struct Account {
    budget: Arc<Inner>,
    id: u64,
}

impl std::fmt::Debug for Account {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Account({} bytes)", self.held())
    }
}

impl Account {
    /// The same account, asked to give memory back in the order `order` among the holders that
    /// can give some back at one level: the lowest first, and those of one order in the order
    /// their accounts were opened. 0 unless set. The levels come first: every holder's cached
    /// memory is asked for before anything dearer of any holder.
    pub fn with_order(self, order: u8) -> Account {
        if let Some(holder) = self.budget.lock().accounts.get_mut(&self.id) {
            holder.order = order;
        }
        self
    }

    /// What the account holds.
    pub fn held(&self) -> usize {
        self.budget.lock().accounts.get(&self.id).map_or(0, |a| a.held)
    }

    /// Says what the holder holds now, after it grew without asking or gave memory back. Waiters
    /// are woken when it went down.
    pub fn set(&self, bytes: usize) {
        let wake = {
            let mut state = self.budget.lock();
            let Some(holder) = state.accounts.get_mut(&self.id) else { return };
            let less = bytes < holder.held;
            holder.held = bytes;
            match less {
                true => std::mem::take(&mut state.waiters),
                false => Vec::new(),
            }
        };
        for waker in wake {
            waker.wake();
        }
    }

    /// Asks for `bytes` more. Granted at once if the total stays under the limit; otherwise the
    /// other holders are asked for what is missing, the cheapest level first up to `up_to`, and the
    /// asker waits for one of them to give memory back. Refused, with nobody asked, when what the
    /// account holds and `bytes` more would not fit under the limit the budget was given even
    /// with all the others can give back up to `up_to` ([`Grant::Refused`]): what the asker could
    /// let go of itself, it lets go of before it asks.
    pub fn request(&self, bytes: usize, up_to: Level) -> Grant {
        let (asks, wait) = {
            let mut state = self.budget.lock();
            let held = state.held();
            if held + bytes <= state.limit {
                if let Some(holder) = state.accounts.get_mut(&self.id) {
                    holder.held += bytes;
                }
                return Grant::Granted;
            }
            let own = state.accounts.get(&self.id).map_or(0, |a| a.held);
            if state.kept_by_others(self.id, up_to) + own + bytes > state.configured {
                return Grant::Refused;
            }
            let missing = held + bytes - state.limit;
            let asks = plan(&state, missing, Some(self.id), up_to);
            let (wait, waker) = Wait::new();
            state.waiters.push(waker);
            (asks, wait)
        };
        for (reclaim, bytes, level) in asks {
            reclaim.reclaim(bytes, level);
        }
        Grant::Wait(wait)
    }

    /// How far every account together is over the limit now: 0 when under it.
    pub fn excess(&self) -> usize {
        let state = self.budget.lock();
        state.held().saturating_sub(state.limit)
    }

    /// Whether `bytes` more would fit under the limit now, without asking anyone.
    pub fn fits(&self, bytes: usize) -> bool {
        self.short_of(bytes) == 0
    }

    /// How many bytes more fit under the limit now, without asking anyone: 0 at the limit and
    /// over it.
    pub fn left(&self) -> usize {
        let state = self.budget.lock();
        state.limit.saturating_sub(state.held())
    }

    /// How many bytes would have to be given back for `bytes` more to fit under the limit now: 0
    /// when they fit.
    pub fn short_of(&self, bytes: usize) -> usize {
        let state = self.budget.lock();
        (state.held() + bytes).saturating_sub(state.limit)
    }

    /// The budget's limit now.
    pub fn limit(&self) -> usize {
        self.budget.lock().limit
    }

    /// The limit the budget was made with, whatever the pressure.
    pub fn configured_limit(&self) -> usize {
        self.budget.lock().configured
    }

    /// The budget's pressure now.
    pub fn pressure(&self) -> Pressure {
        self.budget.lock().pressure
    }

    /// The most the account can ever hold under the limit the budget was given: the limit less
    /// what the other accounts hold and cannot give back at any level. What they hold as cached
    /// memory, or could write to a disk, or hold for work that can be preempted, all counts as
    /// room.
    pub fn room(&self) -> usize {
        self.room_up_to(Level::Preempt)
    }

    /// [`Account::room`] with what the other accounts can give back up to `up_to` only: without
    /// their running work, say, with [`Level::Disk`].
    pub fn room_up_to(&self, up_to: Level) -> usize {
        let state = self.budget.lock();
        state.configured.saturating_sub(state.kept_by_others(self.id, up_to))
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        let wake = {
            let mut state = self.budget.lock();
            state.accounts.remove(&self.id);
            std::mem::take(&mut state.waiters)
        };
        for waker in wake {
            waker.wake();
        }
    }
}

/// A wait that also ends after `after`: what a holder that asked for memory waits on, so that it
/// does not wait for ever when nobody gives anything back.
pub(crate) fn bounded(wait: &Wait, after: Duration) -> Wait {
    let (bounded, waker) = Wait::new();
    let timer = waker.clone();
    // woken by whichever comes first; the other wake does nothing
    if !wait.on_wake(Box::new(move || waker.wake())) {
        timer.wake();
        return bounded;
    }
    std::thread::spawn(move || {
        std::thread::sleep(after);
        timer.wake();
    });
    bounded
}

/// Follows the system's memory pressure until dropped. See
/// [`MemoryBudget::watch_system_pressure`].
pub struct PressureWatch {
    source: *mut c_void,
}

// SAFETY: the dispatch source is reference counted by libdispatch and its functions are thread
// safe; the watch only cancels and releases it.
unsafe impl Send for PressureWatch {}
unsafe impl Sync for PressureWatch {}

#[repr(C)]
struct DispatchSourceType {
    _opaque: [u8; 0],
}

extern "C" {
    static _dispatch_source_type_memorypressure: DispatchSourceType;
    fn dispatch_source_create(
        kind: *const DispatchSourceType,
        handle: usize,
        mask: usize,
        queue: *mut c_void,
    ) -> *mut c_void;
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    fn dispatch_set_context(object: *mut c_void, context: *mut c_void);
    fn dispatch_set_finalizer_f(object: *mut c_void, finalizer: extern "C" fn(*mut c_void));
    fn dispatch_source_set_event_handler_f(source: *mut c_void, handler: extern "C" fn(*mut c_void));
    fn dispatch_source_get_data(source: *mut c_void) -> usize;
    fn dispatch_resume(object: *mut c_void);
    fn dispatch_source_cancel(source: *mut c_void);
    fn dispatch_release(object: *mut c_void);
}

const PRESSURE_NORMAL: usize = 0x1;
const PRESSURE_WARN: usize = 0x2;
const PRESSURE_CRITICAL: usize = 0x4;

/// What the handler gets: the source, to read what happened, and the budget, if it is still there.
struct Context {
    source: *mut c_void,
    budget: Weak<Inner>,
}

extern "C" fn on_pressure(context: *mut c_void) {
    // SAFETY: the context is the box made in `start`, freed only by the finalizer, which runs once
    // the source is cancelled and no handler runs any more
    let context = unsafe { &*(context as *const Context) };
    let data = unsafe { dispatch_source_get_data(context.source) };
    let pressure = if data & PRESSURE_CRITICAL != 0 {
        Pressure::Critical
    } else if data & PRESSURE_WARN != 0 {
        Pressure::Warning
    } else {
        Pressure::Normal
    };
    if let Some(inner) = context.budget.upgrade() {
        MemoryBudget { inner }.set_pressure(pressure);
    }
}

extern "C" fn free_context(context: *mut c_void) {
    if !context.is_null() {
        // SAFETY: made by `Box::into_raw` in `start`, freed once, here
        drop(unsafe { Box::from_raw(context as *mut Context) });
    }
}

impl PressureWatch {
    fn start(budget: Weak<Inner>) -> Result<PressureWatch> {
        // SAFETY: plain libdispatch calls; the context outlives every handler call (see above)
        unsafe {
            let queue = dispatch_get_global_queue(0, 0);
            let mask = PRESSURE_NORMAL | PRESSURE_WARN | PRESSURE_CRITICAL;
            let source = dispatch_source_create(&_dispatch_source_type_memorypressure, 0, mask, queue);
            if source.is_null() {
                return Err(Error::new("libdispatch made no memory pressure source"));
            }
            let context = Box::into_raw(Box::new(Context { source, budget }));
            dispatch_set_context(source, context as *mut c_void);
            dispatch_set_finalizer_f(source, free_context);
            dispatch_source_set_event_handler_f(source, on_pressure);
            dispatch_resume(source);
            Ok(PressureWatch { source })
        }
    }
}

impl Drop for PressureWatch {
    fn drop(&mut self) {
        // SAFETY: the source made in `start`, cancelled and released once
        unsafe {
            dispatch_source_cancel(self.source);
            dispatch_release(self.source);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A holder of `cached` bytes it gives back when asked, by setting its account from outside
    struct Cache {
        cached: AtomicUsize,
        running: AtomicUsize,
        asked: Mutex<Vec<(usize, Level)>>,
    }

    impl Reclaim for Cache {
        fn reclaimable(&self, level: Level) -> usize {
            match level {
                Level::Cached => self.cached.load(Ordering::SeqCst),
                Level::Disk => 0,
                Level::Preempt => self.running.load(Ordering::SeqCst),
            }
        }

        fn reclaim(&self, bytes: usize, level: Level) {
            self.asked.lock().unwrap().push((bytes, level));
        }
    }

    #[test]
    fn the_limit_changes_and_an_account_knows_its_room() {
        let budget = MemoryBudget::new(1000).with_low_water(600);
        let weights = budget.account("weights");
        weights.set(400);
        let cache =
            Arc::new(Cache { cached: AtomicUsize::new(100), running: AtomicUsize::new(250), asked: Mutex::default() });
        let kv = budget.account_with("kv", cache.clone());
        kv.set(450);
        let other = budget.account("other");
        // the weights stay, and so do the 100 of the cache's 450 it cannot give back at any level
        assert_eq!(other.room(), 500);
        assert_eq!(kv.room(), 600);
        cache.running.store(100, Ordering::SeqCst);
        assert_eq!(other.room(), 350);
        // lowered: the low-water mark keeps its share, and cached memory over the limit is asked for
        budget.set_limit(800);
        assert_eq!((budget.limit(), budget.low_water()), (800, 480));
        assert_eq!(*cache.asked.lock().unwrap(), vec![(50, Level::Cached)]);
        assert_eq!(kv.room(), 400);
        let Grant::Wait(wait) = other.request(50, Level::Cached) else { panic!("no wait for what can be had") };
        assert!(!wait.is_woken());
        // raised: whoever waits is woken and can ask again
        budget.set_limit(2000);
        assert!(wait.is_woken());
        assert_eq!((budget.limit(), budget.low_water()), (2000, 1200));
        assert!(matches!(other.request(100, Level::Cached), Grant::Granted));
    }

    #[test]
    fn what_others_hold_as_cached_memory_is_room() {
        // a holder with cached memory only, as a cache of media is: all of it can be had
        let budget = MemoryBudget::new(1000);
        let cache =
            Arc::new(Cache { cached: AtomicUsize::new(600), running: AtomicUsize::new(0), asked: Mutex::default() });
        let media = budget.account_with("media", cache.clone());
        media.set(600);
        let other = budget.account("other");
        assert_eq!(other.room(), 1000);
        let Grant::Wait(_) = other.request(900, Level::Cached) else { panic!("refused what the cache could give") };
        assert_eq!(*cache.asked.lock().unwrap(), vec![(500, Level::Cached)]);
    }

    #[test]
    fn requests_are_granted_under_the_limit_and_ask_others_above_it() {
        let budget = MemoryBudget::new(1000).with_low_water(600);
        let weights = budget.account("weights");
        weights.set(400);
        let cache =
            Arc::new(Cache { cached: AtomicUsize::new(300), running: AtomicUsize::new(200), asked: Mutex::default() });
        let kv = budget.account_with("kv", cache.clone());
        kv.set(500);
        let other = budget.account("other");
        assert!(matches!(other.request(100, Level::Preempt), Grant::Granted));
        assert_eq!(budget.held(), 1000);
        // 250 more: the cache is asked for its cached bytes first, then for 0 of its running ones
        let Grant::Wait(wait) = other.request(250, Level::Preempt) else { panic!("granted above the limit") };
        assert_eq!(*cache.asked.lock().unwrap(), vec![(250, Level::Cached)]);
        assert!(!wait.is_woken());
        kv.set(200);
        assert!(wait.is_woken());
        assert!(matches!(other.request(250, Level::Preempt), Grant::Granted));
        // up to the cached level only: nobody is asked to preempt
        cache.asked.lock().unwrap().clear();
        cache.cached.store(0, Ordering::SeqCst);
        assert!(matches!(other.request(500, Level::Cached), Grant::Refused));
        assert!(cache.asked.lock().unwrap().is_empty());
        drop(kv);
        assert_eq!(budget.held(), 750);
    }

    #[test]
    fn what_nobody_could_make_room_for_is_refused() {
        let budget = MemoryBudget::new(1000);
        let weights = budget.account("weights");
        weights.set(400);
        let cache =
            Arc::new(Cache { cached: AtomicUsize::new(200), running: AtomicUsize::new(100), asked: Mutex::default() });
        let kv = budget.account_with("kv", cache.clone());
        kv.set(400);
        let other = budget.account("other");
        other.set(200);
        // 100 of the cache's 400 stay whatever is asked: 300 more fit once it gave the rest back
        assert_eq!(other.short_of(300), 300);
        assert!(matches!(other.request(300, Level::Preempt), Grant::Wait(_)));
        assert_eq!(*cache.asked.lock().unwrap(), vec![(200, Level::Cached), (100, Level::Preempt)]);
        // one byte more never does, and without preempting 201 do not: nobody is asked
        cache.asked.lock().unwrap().clear();
        assert!(matches!(other.request(301, Level::Preempt), Grant::Refused));
        assert!(matches!(other.request(201, Level::Cached), Grant::Refused));
        assert!(cache.asked.lock().unwrap().is_empty());
        // under critical pressure the limit is lower for a time: a wait, not a refusal
        cache.cached.store(0, Ordering::SeqCst);
        cache.running.store(0, Ordering::SeqCst);
        kv.set(100);
        let budget = budget.with_low_water(600);
        budget.set_pressure(Pressure::Critical);
        let Grant::Wait(wait) = other.request(200, Level::Preempt) else { panic!("refused what fits again later") };
        budget.set_pressure(Pressure::Normal);
        assert!(wait.is_woken());
        assert!(matches!(other.request(200, Level::Preempt), Grant::Granted));
    }

    #[test]
    fn holders_of_a_lower_order_are_asked_first_at_each_level() {
        let cache = |cached, running| {
            Arc::new(Cache {
                cached: AtomicUsize::new(cached),
                running: AtomicUsize::new(running),
                asked: Mutex::default(),
            })
        };
        let budget = MemoryBudget::new(1000);
        let (first, second, third) = (cache(100, 300), cache(100, 0), cache(100, 0));
        // opened in another order than they are asked in
        let c = budget.account_with("third", third.clone()).with_order(2);
        let a = budget.account_with("first", first.clone());
        let b = budget.account_with("second", second.clone()).with_order(1);
        a.set(400);
        b.set(300);
        c.set(300);
        let other = budget.account("other");
        let Grant::Wait(_) = other.request(150, Level::Preempt) else { panic!("granted above the limit") };
        assert_eq!(*first.asked.lock().unwrap(), vec![(100, Level::Cached)]);
        assert_eq!(*second.asked.lock().unwrap(), vec![(50, Level::Cached)]);
        assert!(third.asked.lock().unwrap().is_empty());
        // every holder's cached memory goes before anything dearer of the first
        for cache in [&first, &second, &third] {
            cache.asked.lock().unwrap().clear();
        }
        let Grant::Wait(_) = other.request(350, Level::Preempt) else { panic!("granted above the limit") };
        assert_eq!(*first.asked.lock().unwrap(), vec![(100, Level::Cached), (50, Level::Preempt)]);
        assert_eq!(*second.asked.lock().unwrap(), vec![(100, Level::Cached)]);
        assert_eq!(*third.asked.lock().unwrap(), vec![(100, Level::Cached)]);
        // of one order, the one opened first
        let budget = MemoryBudget::new(1000);
        let (first, second) = (cache(100, 0), cache(100, 0));
        let a = budget.account_with("first", first.clone()).with_order(3);
        let b = budget.account_with("second", second.clone()).with_order(3);
        a.set(500);
        b.set(500);
        let other = budget.account("other");
        let Grant::Wait(_) = other.request(50, Level::Cached) else { panic!("granted above the limit") };
        assert_eq!(*first.asked.lock().unwrap(), vec![(50, Level::Cached)]);
        assert!(second.asked.lock().unwrap().is_empty());
    }

    #[test]
    fn pressure_lowers_what_is_kept() {
        let budget = MemoryBudget::new(1000).with_low_water(600);
        let cache =
            Arc::new(Cache { cached: AtomicUsize::new(300), running: AtomicUsize::new(500), asked: Mutex::default() });
        let kv = budget.account_with("kv", cache.clone());
        kv.set(900);
        budget.set_pressure(Pressure::Warning);
        assert_eq!(budget.limit(), 1000);
        assert_eq!(*cache.asked.lock().unwrap(), vec![(300, Level::Cached)]);
        cache.asked.lock().unwrap().clear();
        budget.set_pressure(Pressure::Critical);
        assert_eq!(budget.limit(), 600);
        assert_eq!(*cache.asked.lock().unwrap(), vec![(300, Level::Cached)]);
        cache.cached.store(0, Ordering::SeqCst);
        cache.asked.lock().unwrap().clear();
        budget.set_pressure(Pressure::Critical);
        assert_eq!(*cache.asked.lock().unwrap(), vec![(300, Level::Preempt)]);
        budget.set_pressure(Pressure::Normal);
        assert_eq!(budget.limit(), 1000);
    }

    #[test]
    fn the_system_pressure_can_be_watched() {
        let budget = MemoryBudget::new(1 << 30);
        let watch = budget.watch_system_pressure().unwrap();
        drop(budget);
        drop(watch);
    }

    #[test]
    fn a_bounded_wait_ends_on_its_own() {
        let (wait, _waker) = Wait::new();
        let bounded = bounded(&wait, Duration::from_millis(10));
        std::thread::sleep(Duration::from_millis(100));
        assert!(bounded.is_woken());
    }
}
