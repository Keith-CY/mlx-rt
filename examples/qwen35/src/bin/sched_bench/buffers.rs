//! Counts the Metal command buffers the process commits, without a change to MLX.
//!
//! MLX has no counter of its commits and mlx-c exposes none, so the count is taken where the
//! commits arrive: [`install`] replaces the `commit` method of the system's command buffer class
//! with one that counts and then calls the original, through the Objective-C runtime's public
//! functions. Every command buffer of the process is counted, whichever thread commits it; the
//! measurement that uses this runs one worker and nothing else.
//!
//! This is a measuring device for this program. It changes a method of a system class for the
//! whole process and has no place in a library.
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use mlx_rt::{Error, Result};

type Id = *mut c_void;
type Selector = *const c_void;
type Commit = unsafe extern "C" fn(Id, Selector);

#[link(name = "objc")]
extern "C" {
    fn sel_registerName(name: *const c_char) -> Selector;
    fn object_getClass(object: Id) -> *mut c_void;
    fn class_getInstanceMethod(class: *mut c_void, name: Selector) -> *mut c_void;
    fn method_getImplementation(method: *mut c_void) -> *const c_void;
    fn method_setImplementation(method: *mut c_void, implementation: Commit) -> *const c_void;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

static COMMITS: AtomicU64 = AtomicU64::new(0);
/// The method that was there before, as an address; 0 until [`install`] has run
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn counted_commit(buffer: Id, selector: Selector) {
    COMMITS.fetch_add(1, Ordering::Relaxed);
    let original: Commit = std::mem::transmute(ORIGINAL.load(Ordering::Relaxed));
    original(buffer, selector)
}

/// Sends a message that takes no arguments and returns an object or nothing.
unsafe fn send(receiver: Id, name: &std::ffi::CStr) -> Id {
    let call: unsafe extern "C" fn(Id, Selector) -> Id = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
    call(receiver, sel_registerName(name.as_ptr()))
}

/// Starts counting. The class is found by making one command buffer of the default device, the
/// kind MLX makes, and asking it.
pub fn install() -> Result<()> {
    if ORIGINAL.load(Ordering::Relaxed) != 0 {
        return Ok(());
    }
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let outcome = (|| {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err(Error::new("no Metal device"));
            }
            let queue = send(device, c"newCommandQueue");
            let buffer = send(queue, c"commandBufferWithUnretainedReferences");
            let method = match buffer.is_null() {
                true => std::ptr::null_mut(),
                false => class_getInstanceMethod(object_getClass(buffer), sel_registerName(c"commit".as_ptr())),
            };
            if method.is_null() {
                return Err(Error::new("the command buffer class has no commit method to count at"));
            }
            // an empty buffer, committed so that it ends the ordinary way
            send(buffer, c"commit");
            ORIGINAL.store(method_getImplementation(method) as usize, Ordering::Relaxed);
            method_setImplementation(method, counted_commit);
            send(queue, c"release");
            send(device, c"release");
            Ok(())
        })();
        objc_autoreleasePoolPop(pool);
        outcome
    }
}

/// How many command buffers have been committed since [`install`].
pub fn committed() -> u64 {
    COMMITS.load(Ordering::Relaxed)
}
