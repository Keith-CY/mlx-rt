//! Images for the vision tower: decoded, turned upright, resized to a size the tower takes and
//! normalized, as mlx-vlm 0.7.4 prepares them (MIT license, <https://github.com/Blaizzy/mlx-vlm>:
//! `load_image` in `mlx_vlm/utils.py`, `Qwen3VLImageProcessor` in
//! `mlx_vlm/models/qwen3_vl/processing_qwen3_vl.py`), so that the tower sees the same numbers.
//!
//! mlx-vlm reads a file with Pillow, turns it as its EXIF orientation says and converts it to RGB
//! ([`crate::image`] does the same here). The processor then picks a size whose sides are
//! multiples of the patch side times the merge side, close to the image's own and within the
//! least and the most pixels of `preprocessor_config.json` ([`target_size`]), resizes the image to
//! it with Pillow's bicubic filter, multiplies the bytes by the rescale factor and normalizes them
//! with the mean and the standard deviation of each channel, in float32 ([`prepare`]). It hands
//! the tower one row per patch, the patches of a merge block together ([`patch_rows`]); the tower
//! here takes the image and lays the rows out itself.
//!
//! An image gives one soft token per merge block: its pixels over the square of the patch side
//! times the merge side. A checkpoint's most pixels can be a great many tokens (16,384 at
//! 16,777,216 pixels, patches of 16 merged 2 by 2); [`ImageOptions::with_soft_token_cap`] holds
//! an image to what the caller's context and memory take.
use std::sync::Arc;

use mlx_rt::serve::MediaPlaces;
use mlx_rt::{Error, Result};
use serde_json::Value;

pub use crate::image::{decode, resize, Rgb, MAX_PIXELS};
use crate::{ImageReader, ImageTokens, PreparedImage};

/// How the processor prepares an image: the tower's sizes, and what `preprocessor_config.json`
/// says.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageOptions {
    /// The side of a patch, in pixels
    pub patch: usize,
    /// Patches are merged in squares of this side into soft tokens
    pub merge: usize,
    /// The frames of a patch: an image is one frame, repeated this many times
    pub temporal_patch: usize,
    /// An image of fewer pixels than this is enlarged
    pub min_pixels: usize,
    /// An image of more pixels than this is reduced
    pub max_pixels: usize,
    /// What a byte is multiplied by, in float32
    pub rescale: f32,
    /// What is subtracted from each channel after that
    pub mean: [f32; 3],
    /// What each channel is then divided by
    pub std: [f32; 3],
    /// The most soft tokens of one image, when the caller set a cap
    /// ([`ImageOptions::with_soft_token_cap`])
    pub soft_token_cap: Option<usize>,
}

impl ImageOptions {
    /// The processor's own values for a tower of these sizes (`Qwen3VLImageProcessor`'s
    /// defaults), which a checkpoint's `preprocessor_config.json` then replaces
    /// ([`ImageOptions::with_preprocessor_config`]).
    pub fn new(patch: usize, merge: usize, temporal_patch: usize) -> ImageOptions {
        ImageOptions {
            patch,
            merge,
            temporal_patch,
            min_pixels: 56 * 56,
            max_pixels: 14 * 14 * 4 * 1280,
            rescale: (1.0f64 / 255.0) as f32,
            mean: [0.5; 3],
            std: [0.5; 3],
            soft_token_cap: None,
        }
    }

    /// Reads a `preprocessor_config.json`, for what it gives (a `processor_config.json` is read
    /// by its `image_processor` entry): the sizes, the least and the most pixels (`size`'s
    /// `shortest_edge` and `longest_edge`, or `min_pixels` and `max_pixels`, which win), the
    /// rescale factor, the means and the standard deviations.
    pub fn with_preprocessor_config(mut self, text: &str) -> Result<ImageOptions> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("preprocessor_config.json: {e}")))?;
        let entry = root.get("image_processor").unwrap_or(&root);
        let flag = |key: &str| entry[key].as_bool();
        if [flag("do_resize"), flag("do_rescale"), flag("do_normalize"), flag("do_convert_rgb")].contains(&Some(false))
        {
            return Err(Error::new(
                "preprocessor_config.json: only RGB images resized, rescaled and normalized are written here",
            ));
        }
        if entry["resample"].as_i64().is_some_and(|r| r != 3) {
            return Err(Error::new("preprocessor_config.json: only the bicubic filter is written here"));
        }
        let number = |value: &Value| value.as_u64().map(|v| v as usize);
        self.patch = number(&entry["patch_size"]).unwrap_or(self.patch);
        self.merge = number(&entry["merge_size"]).unwrap_or(self.merge);
        self.temporal_patch = number(&entry["temporal_patch_size"]).unwrap_or(self.temporal_patch);
        let size = &entry["size"];
        self.min_pixels = number(&entry["min_pixels"]).or(number(&size["shortest_edge"])).unwrap_or(self.min_pixels);
        self.max_pixels = number(&entry["max_pixels"]).or(number(&size["longest_edge"])).unwrap_or(self.max_pixels);
        if let Some(rescale) = entry["rescale_factor"].as_f64() {
            self.rescale = rescale as f32;
        }
        let channels = |key: &str, into: &mut [f32; 3]| -> Result<()> {
            let Some(values) = entry[key].as_array() else { return Ok(()) };
            let values: Vec<f32> = values.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
            *into = values[..].try_into().map_err(|_| Error::new(format!("preprocessor_config.json: {key}")))?;
            Ok(())
        };
        channels("image_mean", &mut self.mean)?;
        channels("image_std", &mut self.std)?;
        if self.patch == 0 || self.merge == 0 || self.temporal_patch == 0 || self.max_pixels < self.min_pixels {
            return Err(Error::new("preprocessor_config.json: sizes of zero, or more pixels at least than at most"));
        }
        if self.std.contains(&0.0) {
            return Err(Error::new("preprocessor_config.json: a standard deviation of zero"));
        }
        Ok(self)
    }

    /// Holds an image to `tokens` soft tokens (one at least), whatever the checkpoint's most
    /// pixels are: [`ImageOptions::target_size`] then takes the most pixels to be at most that
    /// many merge blocks. The sizes of images within the cap stay mlx-vlm's.
    pub fn with_soft_token_cap(mut self, tokens: usize) -> ImageOptions {
        self.soft_token_cap = Some(tokens.max(1));
        self
    }

    /// The size an image of `height` by `width` pixels is resized to, `(height, width)`:
    /// [`target_size`] with these options. Under a cap on the soft tokens the most pixels are the
    /// cap's at most, and the least pixels no more than those; a size that is still over the cap
    /// (the least pixels rounded outward, or a side that is one merge block already) loses merge
    /// blocks from its longer side until it is within.
    pub fn target_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let block = self.patch * self.merge;
        let Some(cap) = self.soft_token_cap else {
            return target_size(height, width, block, self.min_pixels, self.max_pixels);
        };
        let max_pixels = self.max_pixels.min(cap.saturating_mul(block * block));
        let (mut h, mut w) = target_size(height, width, block, self.min_pixels.min(max_pixels), max_pixels)?;
        while (h / block) * (w / block) > cap {
            match h > w {
                true => h -= block,
                false => w -= block,
            }
        }
        Ok((h, w))
    }
}

/// The size an image of `height` by `width` pixels is resized to, `(height, width)`: each side
/// the nearest multiple of `factor` (the patch side times the merge side), and if that is more
/// than `max_pixels` or fewer than `min_pixels`, the image scaled to that many pixels with its
/// sides rounded inward or outward to multiples of `factor` (mlx-vlm's `_smart_resize_image`,
/// with Python's rounding of a half to the even neighbour). An image more than 200 times longer
/// than wide is refused, as there.
pub fn target_size(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(Error::new(format!("an image of {width} by {height} pixels")));
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > 200.0 {
        return Err(Error::new(format!("an image {ratio} times longer than wide: at most 200 times is taken")));
    }
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let mut h_bar = (h / f).round_ties_even() as usize * factor;
    let mut w_bar = (w / f).round_ties_even() as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max((h / beta / f).floor() as usize * factor);
        w_bar = factor.max((w / beta / f).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (h * beta / f).ceil() as usize * factor;
        w_bar = (w * beta / f).ceil() as usize * factor;
    }
    if h_bar == 0 || w_bar == 0 {
        return Err(Error::new(format!("an image of {width} by {height} pixels is too small to resize")));
    }
    Ok((h_bar, w_bar))
}

/// An image as the tower takes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    pub height: usize,
    pub width: usize,
    /// `[3, height, width]`, channel by channel, normalized
    pub pixels: Vec<f32>,
    pub soft_tokens: usize,
}

/// Resizes the image to the size the options give it and normalizes it, channels first.
pub fn prepare(image: &Rgb, options: &ImageOptions) -> Result<Prepared> {
    let block = options.patch * options.merge;
    let (height, width) = options.target_size(image.height, image.width)?;
    let soft_tokens = (height / block) * (width / block);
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
            pixels[c * plane + i] = (pixel[c] as f32 * options.rescale - options.mean[c]) / options.std[c];
        }
    }
    Ok(Prepared { height, width, pixels, soft_tokens })
}

/// The image as the rows mlx-vlm's processor hands its tower (`pixel_values`): one row per patch,
/// the patches of a merge block one after another, the blocks row by row; in a row the channels,
/// for each the frame `temporal_patch` times, row by row. `patches * 3 * temporal_patch * patch *
/// patch` values. [`super::vision::Vision::encode`] makes the same rows from the image itself;
/// [`super::vision::Vision::encode_rows`] takes these.
pub fn patch_rows(image: &Prepared, options: &ImageOptions) -> Vec<f32> {
    let (p, m, t) = (options.patch, options.merge, options.temporal_patch);
    let (rows, columns) = (image.height / p, image.width / p);
    let plane = image.height * image.width;
    let mut out = Vec::with_capacity(rows * columns * 3 * t * p * p);
    for block_row in 0..rows / m {
        for block_column in 0..columns / m {
            for row in block_row * m..(block_row + 1) * m {
                for column in block_column * m..(block_column + 1) * m {
                    for c in 0..3 {
                        for _ in 0..t {
                            for y in row * p..(row + 1) * p {
                                let at = c * plane + y * image.width + column * p;
                                out.extend_from_slice(&image.pixels[at..at + p]);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Where the text model's rotary encoding has the tokens of an image of `rows` by `columns` tokens,
/// which the tower gives row after row: the token of a row and column is at the image's place on
/// the first axis, that plus its row on the second and that plus its column on the third, and the
/// text after the image goes on from the image's place plus the larger of its sides
/// (transformers' `get_rope_index` for Qwen3-VL, which mlx-vlm 0.7.4 follows).
pub fn grid_places(rows: usize, columns: usize) -> MediaPlaces {
    let offsets = (0..rows).flat_map(|row| (0..columns).map(move |column| [0, row as i32, column as i32])).collect();
    MediaPlaces { offsets, advance: rows.max(columns) as u32 }
}

/// Image files as mlx-vlm prepares them for the tower ([`decode`], [`prepare`]), and the tokens
/// that stand for an image in a prompt: what a loader gives the
/// [`Registry`](crate::Registry) beside the tower.
#[derive(Debug, Clone, PartialEq)]
pub struct Reader {
    pub options: ImageOptions,
    pub tokens: ImageTokens,
}

impl Reader {
    pub fn new(options: ImageOptions, tokens: ImageTokens) -> Arc<Reader> {
        Arc::new(Reader { options, tokens })
    }
}

impl ImageReader for Reader {
    fn prepare(&self, file: &[u8]) -> Result<PreparedImage> {
        let Prepared { height, width, pixels, soft_tokens } = prepare(&decode(file)?, &self.options)?;
        let block = self.options.patch * self.options.merge;
        let places = Some(grid_places(height / block, width / block));
        Ok(PreparedImage { height, width, pixels, soft_tokens, places })
    }

    fn tokens(&self) -> ImageTokens {
        self.tokens
    }
}
