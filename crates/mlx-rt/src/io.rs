//! Reading and writing weights in the safetensors format.
use std::collections::HashMap;
use std::ffi::{c_char, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::error::{c_string, check, install_handler, Error, Result};

/// The arrays of a safetensors file by name, and the text metadata from its header.
///
/// The header is read here; the values of each array are read from the file when the array is
/// first evaluated, so a model's weights do not all have to fit in memory at once. MLX keeps the
/// file open for as long as an array that has not been read refers to it. Evaluate the arrays
/// before writing to the same path.
pub fn load_safetensors(path: impl AsRef<Path>) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
    install_handler();
    let file = c_path(path.as_ref())?;
    let mut arrays = ArrayMap::new();
    let mut metadata = TextMap::new();
    // reading a file is a CPU operation in MLX; the arrays it gives are used on the GPU like any other
    let stream = Stream::default_cpu();
    check(unsafe { sys::mlx_load_safetensors(&mut arrays.raw, &mut metadata.raw, file.as_ptr(), stream.raw) })?;
    Ok((arrays.entries()?, metadata.entries()?))
}

/// Writes the arrays, evaluating them first, and the metadata to a safetensors file. An existing
/// file is replaced once the new one is complete.
///
/// The path has to end in `.safetensors`: MLX would otherwise write to that path with the extension
/// added.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    arrays: &HashMap<String, Array>,
    metadata: &HashMap<String, String>,
) -> Result<()> {
    install_handler();
    let path = path.as_ref();
    if path.extension().is_none_or(|e| e != "safetensors") {
        return Err(Error::new(format!("{} does not end in .safetensors", path.display())));
    }
    let file = c_path(path)?;
    let array_map = ArrayMap::new();
    for (name, array) in arrays {
        let name = c_string(name)?;
        check(unsafe { sys::mlx_map_string_to_array_insert(array_map.raw, name.as_ptr(), array.raw) })?;
    }
    let text_map = TextMap::new();
    for (key, value) in metadata {
        let (key, value) = (c_string(key)?, c_string(value)?);
        check(unsafe { sys::mlx_map_string_to_string_insert(text_map.raw, key.as_ptr(), value.as_ptr()) })?;
    }
    check(unsafe { sys::mlx_save_safetensors(file.as_ptr(), array_map.raw, text_map.raw) })
}

/// The version of the MLX core this library was built with, such as `0.32.5`.
pub fn version() -> Result<String> {
    install_handler();
    let mut text = Text::new();
    check(unsafe { sys::mlx_version(&mut text.raw) })?;
    text.get()
}

fn c_path(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::new(format!("{} has a zero byte in it", path.display())))
}

/// Copies text mlx-c owns. Names and metadata are UTF-8 in a safetensors file.
///
/// # Safety
/// `text` is null or points to a zero-terminated string that stays valid during the call.
unsafe fn owned(text: *const c_char) -> Result<String> {
    if text.is_null() {
        return Err(Error::new("MLX returned no text"));
    }
    CStr::from_ptr(text).to_str().map(str::to_owned).map_err(|_| Error::new("MLX returned text that is not UTF-8"))
}

/// mlx-c's map from names to arrays. It holds its own references to the arrays and is freed on
/// drop.
struct ArrayMap {
    raw: sys::mlx_map_string_to_array,
}

impl ArrayMap {
    fn new() -> Self {
        ArrayMap { raw: unsafe { sys::mlx_map_string_to_array_new() } }
    }

    /// Every entry, each array as a new handle that outlives the map.
    fn entries(&self) -> Result<HashMap<String, Array>> {
        /// Frees mlx-c's iterator on every way out of the loop.
        struct Walk(sys::mlx_map_string_to_array_iterator);
        impl Drop for Walk {
            fn drop(&mut self) {
                unsafe { sys::mlx_map_string_to_array_iterator_free(self.0) };
            }
        }
        let walk = Walk(unsafe { sys::mlx_map_string_to_array_iterator_new(self.raw) });
        let mut out = HashMap::new();
        loop {
            let mut name: *const c_char = std::ptr::null();
            let mut array = Array::empty();
            // 0 is an entry, 2 the end, anything else a failure
            match unsafe { sys::mlx_map_string_to_array_iterator_next(&mut name, &mut array.raw, walk.0) } {
                0 => out.insert(unsafe { owned(name) }?, array),
                2 => return Ok(out),
                status => return check(status).map(|_| out),
            };
        }
    }
}

impl Drop for ArrayMap {
    fn drop(&mut self) {
        unsafe { sys::mlx_map_string_to_array_free(self.raw) };
    }
}

/// mlx-c's map from text to text, freed on drop.
struct TextMap {
    raw: sys::mlx_map_string_to_string,
}

impl TextMap {
    fn new() -> Self {
        TextMap { raw: unsafe { sys::mlx_map_string_to_string_new() } }
    }

    fn entries(&self) -> Result<HashMap<String, String>> {
        struct Walk(sys::mlx_map_string_to_string_iterator);
        impl Drop for Walk {
            fn drop(&mut self) {
                unsafe { sys::mlx_map_string_to_string_iterator_free(self.0) };
            }
        }
        let walk = Walk(unsafe { sys::mlx_map_string_to_string_iterator_new(self.raw) });
        let mut out = HashMap::new();
        loop {
            let mut key: *const c_char = std::ptr::null();
            let mut value: *const c_char = std::ptr::null();
            // the two pointers are into the map, which outlives this loop
            match unsafe { sys::mlx_map_string_to_string_iterator_next(&mut key, &mut value, walk.0) } {
                0 => out.insert(unsafe { owned(key) }?, unsafe { owned(value) }?),
                2 => return Ok(out),
                status => return check(status).map(|_| out),
            };
        }
    }
}

impl Drop for TextMap {
    fn drop(&mut self) {
        unsafe { sys::mlx_map_string_to_string_free(self.raw) };
    }
}

/// mlx-c's string, for the calls that hand text back through one. Freed on drop.
struct Text {
    raw: sys::mlx_string,
}

impl Text {
    fn new() -> Self {
        Text { raw: unsafe { sys::mlx_string_new() } }
    }

    fn get(&self) -> Result<String> {
        unsafe { owned(sys::mlx_string_data(self.raw)) }
    }
}

impl Drop for Text {
    fn drop(&mut self) {
        unsafe { sys::mlx_string_free(self.raw) };
    }
}
