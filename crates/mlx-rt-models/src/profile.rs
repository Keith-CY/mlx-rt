//! A hook for profiles: a function this thread's forward passes call inside their layers, with
//! the name of the part just built and its array. A profile sets one that evaluates the array and
//! reads a clock, so that the time between two calls is the part's; with none set (as always
//! outside a profile) a call is one check of a thread-local flag.
//!
//! The parts' names are not an interface: they change with the code they are in.
use std::cell::{Cell, RefCell};

use mlx_rt::{Array, Result};

/// What [`set`] takes: a part's name and the array it built.
pub type Hook = Box<dyn FnMut(&'static str, &Array) -> Result<()>>;

thread_local! {
    static SET: Cell<bool> = const { Cell::new(false) };
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Makes `hook` what this thread's forward passes call inside their layers, or with `None`
/// nothing. Returns the hook there was.
pub fn set(hook: Option<Hook>) -> Option<Hook> {
    SET.with(|set| set.set(hook.is_some()));
    HOOK.with(|slot| slot.replace(hook))
}

/// Calls the thread's hook, if one is set.
#[cfg(any(feature = "qwen35", feature = "qwen4"))]
#[inline]
pub(crate) fn mark(name: &'static str, built: &Array) -> Result<()> {
    if !SET.with(Cell::get) {
        return Ok(());
    }
    HOOK.with(|slot| match slot.borrow_mut().as_mut() {
        Some(hook) => hook(name, built),
        None => Ok(()),
    })
}
