//! Arrays over memory that MLX does not own.
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{check, install_handler, Result};

/// What is called once MLX no longer needs memory it was given.
type Release = Box<dyn FnOnce() + Send>;

/// Called by the runtime layer exactly once, on whatever thread lets go of the memory last.
unsafe extern "C" fn release_external(payload: *mut c_void) {
    let release = Box::from_raw(payload.cast::<Release>());
    let _ = catch_unwind(AssertUnwindSafe(release));
}

impl Array {
    /// An array of `shape` and `dtype` over `length` bytes at `data`, memory the caller owns, and
    /// whether MLX copied it (`true`) or took it as it is (`false`).
    ///
    /// MLX takes the memory without a copy when `data` starts on a page boundary (16 KiB on Apple
    /// silicon) and Metal accepts it for a buffer without a copy (`newBufferWithBytesNoCopy`);
    /// Apple documents `length` as a whole number of pages too. Otherwise MLX copies the
    /// values into memory of its own, and says so here, where mlx-c's
    /// `mlx_array_new_data_managed` does not. MLX never writes into memory it was given this way.
    ///
    /// `release` is called exactly once: without a copy, when MLX no longer needs the memory,
    /// which is after the last array using it is gone *and* the GPU work that read it has
    /// completed, possibly on a thread of Metal's; after a copy, or if this fails, before this
    /// returns. It must not call MLX.
    ///
    /// # Safety
    ///
    /// `data` must point to `length` bytes that stay valid, and are not changed while an array
    /// reads them, until `release` is called. `length` must be at least the array's size in bytes.
    pub unsafe fn from_external(
        data: *mut u8,
        length: usize,
        shape: &[i32],
        dtype: Dtype,
        release: impl FnOnce() + Send + 'static,
    ) -> Result<(Array, bool)> {
        install_handler();
        let release: Release = Box::new(release);
        let payload = Box::into_raw(Box::new(release));
        let mut out = Array::empty();
        let mut copied = false;
        check(sys::mlx_rt_array_new_external(
            &mut out.raw,
            &mut copied,
            data.cast(),
            length,
            shape.as_ptr(),
            shape.len() as i32,
            dtype.raw(),
            payload.cast(),
            Some(release_external),
        ))?;
        Ok((out, copied))
    }

    /// An array over a part of this one's memory, which must be computed: `shape` and `dtype`
    /// from `offset` bytes into it. Nothing is copied, and the part keeps the memory alive.
    /// `offset` must be a multiple of the size of an element of `dtype`, and the part must lie
    /// within the array.
    pub(crate) fn part(&self, offset: usize, shape: &[i32], dtype: Dtype) -> Result<Array> {
        install_handler();
        let mut out = Array::empty();
        check(unsafe {
            sys::mlx_rt_array_new_part(&mut out.raw, self.raw, offset, shape.as_ptr(), shape.len() as i32, dtype.raw())
        })?;
        Ok(out)
    }
}

/// The page size of the virtual memory: what [`Array::from_external`] needs memory aligned to.
pub fn page_size() -> usize {
    unsafe { sys::mlx_rt_page_size() }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    /// Two pages on a page boundary holding 0, 1, 2, ... as float32, freed when `released`
    /// counts one, and the bytes as an array.
    fn two_pages(released: &Arc<AtomicUsize>) -> (Array, bool) {
        let size = 2 * page_size();
        let layout = std::alloc::Layout::from_size_align(size, page_size()).unwrap();
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base.is_null());
        for i in 0..size / 4 {
            unsafe { base.cast::<f32>().add(i).write(i as f32) };
        }
        let (released, address) = (released.clone(), base as usize);
        let release = move || {
            unsafe { std::alloc::dealloc(address as *mut u8, layout) };
            released.fetch_add(1, Ordering::SeqCst);
        };
        unsafe { Array::from_external(base, size, &[size as i32], Dtype::Uint8, release) }.unwrap()
    }

    #[test]
    fn a_part_reads_the_memory_where_it_lies_and_keeps_it() {
        let released = Arc::new(AtomicUsize::new(0));
        let (whole, copied) = two_pages(&released);
        let first = (page_size() / 4) as f32;
        let part = whole.part(page_size(), &[2, 3], Dtype::Float32).unwrap();
        let other = whole.part(8, &[2], Dtype::Float32).unwrap();
        assert_eq!((part.shape(), part.dtype()), (vec![2, 3], Some(Dtype::Float32)));
        assert_eq!(part.to_vec_f32().unwrap(), (0..6).map(|i| first + i as f32).collect::<Vec<_>>());
        assert_eq!(other.to_vec_f32().unwrap(), [2.0, 3.0]);
        // computed with as any array is, alone and with another part of the same memory
        let ones = Array::from_slice(&[1.0f32; 3], &[3]).unwrap();
        let product = part.matmul(&ones).unwrap();
        assert_eq!(product.to_vec_f32().unwrap(), [3.0 * first + 3.0, 3.0 * first + 12.0]);
        assert_eq!(part.at(0, 1).unwrap().sum(None, false).unwrap().item_f32().unwrap(), 3.0 * first + 12.0);
        assert_eq!(other.add(&part.reshape(&[3, 2]).unwrap()).unwrap().to_vec_f32().unwrap()[5], first + 8.0);
        // the last part keeps the memory after the whole is gone
        drop((whole, other, product));
        crate::synchronize().unwrap();
        assert_eq!(released.load(Ordering::SeqCst), usize::from(copied));
        assert_eq!(part.to_vec_f32().unwrap()[5], first + 5.0);
        drop(part);
        for _ in 0..500 {
            if released.load(Ordering::SeqCst) > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_part_outside_its_array_is_an_error() {
        let released = Arc::new(AtomicUsize::new(0));
        let (whole, _) = two_pages(&released);
        let size = 2 * page_size();
        assert!(whole.part(size - 8, &[2], Dtype::Float32).is_ok());
        for (offset, shape) in [(size - 4, vec![2]), (size, vec![1]), (0, vec![size as i32 / 4 + 1]), (0, vec![0])] {
            let error = whole.part(offset, &shape, Dtype::Float32).unwrap_err();
            assert!(error.message().contains("does not lie within"), "{error}");
        }
        // not on an element of the type
        assert!(whole.part(2, &[1], Dtype::Float32).is_err());
        assert!(whole.part(2, &[1], Dtype::Bfloat16).is_ok());
        // of an array that is not computed
        let pending = whole.add(&whole).unwrap();
        let error = pending.part(0, &[1], Dtype::Uint8).unwrap_err();
        assert!(error.message().contains("not computed"), "{error}");
    }
}
