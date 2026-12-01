use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Once;

/// What went wrong: what MLX said when an operation failed, or what a caller of this library says
/// about a failure of its own with [`Error::new`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
    cancelled: bool,
}

impl Error {
    /// An error with a message of the caller's own. A job on a [`Worker`](crate::Worker) returns
    /// this library's `Result`, and not all that fails in a job is an MLX call: a weight that is
    /// missing from a file, a prompt longer than the context.
    pub fn new(message: impl Into<String>) -> Self {
        Error { message: message.into(), cancelled: false }
    }

    /// The error of a task that was cancelled.
    pub(crate) fn cancelled(message: impl Into<String>) -> Self {
        Error { message: message.into(), cancelled: true }
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// True for what [`Task::wait`](crate::Task::wait) returns when the task was cancelled before
    /// it ended, and for nothing else: an engine can tell a request that was called off from one
    /// that failed.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled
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

/// Replaces mlx-c's default handler (print and `exit`) with one that records the message.
/// mlx-c calls the handler on the thread that made the failing call.
pub(crate) fn install_handler() {
    INSTALL.call_once(|| unsafe {
        mlx_rt_sys::mlx_set_error_handler(Some(record), std::ptr::null_mut(), None);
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
