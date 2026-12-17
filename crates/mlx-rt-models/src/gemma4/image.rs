//! Images for the vision tower: decoded, turned upright, resized to the tower's budget and scaled
//! to `[0, 1]`, as mlx-vlm 0.8.3 prepares them (`load_image` in `mlx_vlm/utils.py`,
//! `Gemma4ImageProcessor` in `mlx_vlm/models/gemma4/processing_gemma4.py`), so that the tower sees
//! the same numbers.
//!
//! mlx-vlm reads a file with Pillow, turns it as its EXIF orientation says, converts it to RGB
//! (an alpha channel is dropped, grey and palette colours expanded), resizes it with Pillow's
//! bicubic filter to the largest size within the budget whose sides are multiples of the patch
//! side times the pooling side, keeping the aspect ratio, and multiplies the bytes by the
//! rescale factor in float32. Reading the file and the resize are [`crate::image`]'s, whose bytes
//! are Pillow's bytes for a PNG file and a step or two away for a JPEG file.
use mlx_rt::{Error, Result};

pub use crate::image::{decode, resize, Rgb, MAX_PIXELS};

/// The size an image of `height` by `width` pixels is resized to: the largest whose patches fit
/// in `max_patches`, with sides in multiples of `patch * pooling`, close to the image's aspect
/// ratio (mlx-vlm's `get_aspect_ratio_preserving_size`). `(height, width)`.
pub fn target_size(
    height: usize,
    width: usize,
    patch: usize,
    max_patches: usize,
    pooling: usize,
) -> Result<(usize, usize)> {
    let target_pixels = (max_patches * patch * patch) as f64;
    let factor = (target_pixels / (height as f64 * width as f64)).sqrt();
    let side = pooling * patch;
    let mut target_height = (factor * height as f64 / side as f64).floor() as usize * side;
    let mut target_width = (factor * width as f64 / side as f64).floor() as usize * side;
    if target_height == 0 && target_width == 0 {
        return Err(Error::new("an image too small to resize"));
    }
    let longest = (max_patches / (pooling * pooling)) * side;
    if target_height == 0 {
        target_height = side;
        target_width = ((width as f64 / height as f64).floor() as usize * side).min(longest);
    } else if target_width == 0 {
        target_width = side;
        target_height = ((height as f64 / width as f64).floor() as usize * side).min(longest);
    }
    Ok((target_height, target_width))
}

/// How the processor prepares an image: from `processor_config.json` or the vision config.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageOptions {
    pub patch: usize,
    pub pooling: usize,
    /// The most soft tokens of one image
    pub soft_tokens: usize,
    /// What a byte is multiplied by, in float32
    pub rescale: f32,
}

impl ImageOptions {
    /// Reads the `image_processor` entry of a `processor_config.json`, for what it gives.
    pub fn with_processor_config(mut self, text: &str) -> Result<ImageOptions> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("processor_config.json: {e}")))?;
        let entry = root.get("image_processor").unwrap_or(&root);
        let flag = |key: &str| entry[key].as_bool();
        if flag("do_normalize") == Some(true) || flag("do_resize") == Some(false) || flag("do_rescale") == Some(false) {
            return Err(Error::new("processor_config.json: only resizing and rescaling are written here"));
        }
        if entry["resample"].as_i64().is_some_and(|r| r != 3) {
            return Err(Error::new("processor_config.json: only the bicubic filter is written here"));
        }
        let number = |key: &str| entry[key].as_u64().map(|v| v as usize);
        self.patch = number("patch_size").unwrap_or(self.patch);
        self.pooling = number("pooling_kernel_size").unwrap_or(self.pooling);
        self.soft_tokens = number("max_soft_tokens").unwrap_or(self.soft_tokens);
        if let Some(rescale) = entry["rescale_factor"].as_f64() {
            self.rescale = rescale as f32;
        }
        Ok(self)
    }
}

/// An image as the tower takes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    pub height: usize,
    pub width: usize,
    /// `[3, height, width]`, channel by channel
    pub pixels: Vec<f32>,
    pub soft_tokens: usize,
}

/// Resizes the image to the budget and scales it, channels first.
pub fn prepare(image: &Rgb, options: &ImageOptions) -> Result<Prepared> {
    let (patch, pooling) = (options.patch, options.pooling);
    let max_patches = options.soft_tokens * pooling * pooling;
    let (height, width) = target_size(image.height, image.width, patch, max_patches, pooling)?;
    let resized;
    let image = match (height, width) == (image.height, image.width) {
        true => image,
        false => {
            resized = resize(image, width, height);
            &resized
        }
    };
    let plane = height * width;
    let mut pixels = vec![0f32; 3 * plane];
    for (i, pixel) in image.data.chunks_exact(3).enumerate() {
        for c in 0..3 {
            pixels[c * plane + i] = pixel[c] as f32 * options.rescale;
        }
    }
    let soft_tokens = (height / patch) * (width / patch) / (pooling * pooling);
    Ok(Prepared { height, width, pixels, soft_tokens })
}
