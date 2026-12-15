use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Once;

/// What went wrong: what MLX said when an operation failed, or what a caller of this library says
/// about a failure of its own with [`Error::new`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
    kind: Kind,
}

/// What [`Error::is_cancelled`], [`Error::is_lent`] and [`Error::is_no_room`] tell apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Failed,
    Cancelled,
    /// A value was asked for that a step at this nesting depth has borrowed
    Lent(usize),
    /// What was asked for needs more memory than there can be for it
    NoRoom,
}

impl Error {
    /// An error with a message of the caller's own. A job on a [`Worker`](crate::Worker) returns
    /// this library's `Result`, and not all that fails in a job is an MLX call: a weight that is
    /// missing from a file, a prompt longer than the context.
    pub fn new(message: impl Into<String>) -> Self {
        Error { message: message.into(), kind: Kind::Failed }
    }

    /// The error of a task that was cancelled.
    pub(crate) fn cancelled(message: impl Into<String>) -> Self {
        Error { message: message.into(), kind: Kind::Cancelled }
    }

    /// The error of work that needs more memory than its limits leave it.
    pub(crate) fn no_room(message: impl Into<String>) -> Self {
        Error { message: message.into(), kind: Kind::NoRoom }
    }

    /// The error of asking for a value that a step at nesting depth `holder` has borrowed.
    pub(crate) fn lent(holder: usize, message: impl Into<String>) -> Self {
        Error { message: message.into(), kind: Kind::Lent(holder) }
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// True for what [`Task::wait`](crate::Task::wait) returns when the task was cancelled before
    /// it ended, and for what [`Cx::yield_point`](crate::Cx::yield_point) returns in a step of a
    /// cancelled task; for nothing else. An engine can tell a request that was called off from one
    /// that failed.
    pub fn is_cancelled(&self) -> bool {
        self.kind == Kind::Cancelled
    }

    /// True when a step that was let in at a [yield point](crate::Cx::yield_point) asked for a
    /// value that the step which yielded has borrowed. Returned from the step as it is, this error
    /// has the worker call the step again once the step that yielded has returned; see
    /// [`Cx::yield_point`](crate::Cx::yield_point).
    pub fn is_lent(&self) -> bool {
        matches!(self.kind, Kind::Lent(_))
    }

    /// True for the failure of a request to a [`Batcher`](crate::serve::Batcher) that can never
    /// run: its sequence is longer than the batcher's blocks hold, or than the memory its
    /// [`MemoryBudget`](crate::serve::MemoryBudget) leaves it. A shorter request, or a higher
    /// limit, is what helps; trying the same one again does not.
    pub fn is_no_room(&self) -> bool {
        self.kind == Kind::NoRoom
    }

    /// The nesting depth of the step that holds the value, for an error of [`Error::is_lent`].
    pub(crate) fn lent_by(&self) -> Option<usize> {
        match self.kind {
            Kind::Lent(holder) => Some(holder),
            _ => None,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

thread_local! {
    /// The last message MLX reported on this thread, until the failed call picks it up.
    static LAST: RefCell<Option<String>> = const { RefCell::new(None) };
}

static INSTALL: Once = Once::new();

unsafe extern "C" fn record(message: *const c_char, _data: *mut c_void) {
    let text = if message.is_null() {
        String::from("MLX reported an error without a message")
    } else {
        CStr::from_ptr(message).to_string_lossy().into_owned()
    };
    LAST.with(|slot| *slot.borrow_mut() = Some(text));
}

/// Replaces mlx-c's default handler (print and `exit`) with one that records the message, and
/// gives MLX the embedded shader library (`embed-metallib`).
/// mlx-c calls the handler on the thread that made the failing call.
pub(crate) fn install_handler() {
    INSTALL.call_once(|| {
        unsafe { mlx_rt_sys::mlx_set_error_handler(Some(record), std::ptr::null_mut(), None) };
        // before MLX's first use of the GPU, which loads the shader library
        #[cfg(feature = "embed-metallib")]
        crate::metal::register_embedded();
    });
}

/// Turns an mlx-c status code into a `Result`, taking the recorded message with it.
pub(crate) fn check(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = LAST.with(|slot| slot.borrow_mut().take());
    Err(Error::new(message.unwrap_or_else(|| format!("MLX call failed with status {status}"))))
}

/// Text as mlx-c takes it. A zero byte inside cannot be passed on and is an error.
pub(crate) fn c_string(text: &str) -> Result<CString> {
    CString::new(text).map_err(|_| Error::new(format!("{text:?} has a zero byte in it")))
}
