//! The quality-of-service class of the calling thread, through the system's pthread functions
//! (`<pthread/qos.h>`). Only what the measurement of two threads at different classes needs.
use std::ffi::c_void;

use mlx_rt::{Error, Result};

/// The classes of `<sys/qos.h>`, by their values there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qos {
    UserInteractive = 0x21,
    Default = 0x15,
    Utility = 0x11,
    Background = 0x09,
}

extern "C" {
    fn pthread_self() -> *mut c_void;
    fn pthread_set_qos_class_self_np(class: u32, relative_priority: i32) -> i32;
    fn pthread_get_qos_class_np(thread: *mut c_void, class: *mut u32, relative_priority: *mut i32) -> i32;
}

impl Qos {
    pub fn name(self) -> &'static str {
        match self {
            Qos::UserInteractive => "user-interactive",
            Qos::Default => "default",
            Qos::Utility => "utility",
            Qos::Background => "background",
        }
    }

    /// Gives the calling thread this class.
    pub fn set(self) -> Result<()> {
        match unsafe { pthread_set_qos_class_self_np(self as u32, 0) } {
            0 => Ok(()),
            code => Err(Error::new(format!("setting the thread's class to {}: error {code}", self.name()))),
        }
    }
}

/// The class the calling thread has, by name; a thread that was never given one is "unspecified".
pub fn current() -> String {
    let (mut class, mut relative) = (0u32, 0i32);
    if unsafe { pthread_get_qos_class_np(pthread_self(), &mut class, &mut relative) } != 0 {
        return String::from("unknown");
    }
    for known in [Qos::UserInteractive, Qos::Default, Qos::Utility, Qos::Background] {
        if known as u32 == class {
            return known.name().to_string();
        }
    }
    match class {
        0 => String::from("unspecified"),
        0x19 => String::from("user-initiated"),
        other => format!("class {other:#x}"),
    }
}
