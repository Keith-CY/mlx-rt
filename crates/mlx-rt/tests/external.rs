//! Arrays over memory MLX does not own (`Array::from_external`): when MLX takes it without a copy,
//! when it copies, and when and where the memory is released.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use mlx_rt::{page_size, Array, Dtype};

/// Memory of `pages` pages that starts on a page boundary, released by a flag.
struct Pages {
    base: *mut u8,
    layout: std::alloc::Layout,
}

unsafe impl Send for Pages {}

impl Pages {
    fn new(pages: usize) -> Pages {
        let layout = std::alloc::Layout::from_size_align(pages * page_size(), page_size()).unwrap();
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base.is_null());
        Pages { base, layout }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.base, self.layout) };
    }
}

/// Where and how often a release ran.
#[derive(Default)]
struct Released {
    count: AtomicUsize,
    on: Mutex<Option<ThreadId>>,
}

fn released_by(pages: Pages, released: &Arc<Released>) -> impl FnOnce() + Send + 'static {
    let released = released.clone();
    move || {
        drop(pages);
        *released.on.lock().unwrap() = Some(thread::current().id());
        released.count.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn page_aligned_memory_is_taken_without_a_copy_and_released_once_after_use() {
    let pages = Pages::new(1);
    let values: Vec<f32> = (0..64).map(|v| v as f32).collect();
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), pages.base.cast::<f32>(), values.len()) };
    let base = pages.base;
    let released = Arc::new(Released::default());
    let (array, copied) =
        unsafe { Array::from_external(base, page_size(), &[8, 8], Dtype::Float32, released_by(pages, &released)) }
            .unwrap();
    assert!(!copied);
    // not released while the array is there
    assert_eq!(released.count.load(Ordering::SeqCst), 0);
    // GPU work reads it in place
    let doubled = array.mul_scalar(2.0).unwrap();
    let sum = array.sum(None, false).unwrap();
    assert_eq!(sum.item_f32().unwrap(), (0..64).sum::<i32>() as f32);
    assert_eq!(released.count.load(Ordering::SeqCst), 0);
    drop(array);
    drop(sum);
    // the pending work holds it until it has run
    assert_eq!(doubled.to_vec_f32().unwrap(), values.iter().map(|v| v * 2.0).collect::<Vec<_>>());
    drop(doubled);
    // released once, possibly on a thread of Metal's after the GPU work completed
    for _ in 0..500 {
        if released.count.load(Ordering::SeqCst) > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(released.count.load(Ordering::SeqCst), 1);
    println!("released on {:?}, the test ran on {:?}", released.on.lock().unwrap(), thread::current().id());
}

#[test]
fn memory_off_a_page_boundary_is_copied_and_released_at_once() {
    let pages = Pages::new(1);
    let base = unsafe { pages.base.add(64) };
    unsafe { std::ptr::copy_nonoverlapping([1.5f32, 2.5].as_ptr(), base.cast::<f32>(), 2) };
    let released = Arc::new(Released::default());
    let (array, copied) =
        unsafe { Array::from_external(base, 8, &[2], Dtype::Float32, released_by(pages, &released)) }.unwrap();
    assert!(copied);
    assert_eq!(released.count.load(Ordering::SeqCst), 1);
    assert_eq!(*released.on.lock().unwrap(), Some(thread::current().id()));
    // the copy has the values, and does not need the memory
    assert_eq!(array.to_vec_f32().unwrap(), [1.5, 2.5]);
}

#[test]
fn memory_too_short_for_the_shape_is_an_error_and_released() {
    let pages = Pages::new(1);
    let base = pages.base;
    let released = Arc::new(Released::default());
    let error =
        unsafe { Array::from_external(base, 16, &[8], Dtype::Float32, released_by(pages, &released)) }.unwrap_err();
    assert!(error.message().contains("needs 32 bytes"), "{error}");
    assert_eq!(released.count.load(Ordering::SeqCst), 1);
}
