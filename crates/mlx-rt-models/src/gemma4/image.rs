//! Images for the vision tower: decoded, turned upright, resized to the tower's budget and scaled
//! to `[0, 1]`, as mlx-vlm 0.8.3 prepares them (`load_image` in `mlx_vlm/utils.py`,
//! `Gemma4ImageProcessor` in `mlx_vlm/models/gemma4/processing_gemma4.py`), so that the tower sees
//! the same numbers.
//!
//! mlx-vlm reads a file with Pillow, turns it as its EXIF orientation says, converts it to RGB
//! (an alpha channel is dropped, grey and palette colours expanded), resizes it with Pillow's
//! bicubic filter to the largest size within the budget whose sides are multiples of the patch
//! side times the pooling side, keeping the aspect ratio, and multiplies the bytes by the
//! rescale factor in float32. The resize here is Pillow's (`libImaging/Resample.c`): separable,
//! horizontal pass first, coefficients in fixed point with 22 fractional bits, so that its bytes
//! are Pillow's bytes.
//!
//! PNG files decode to the same bytes as with Pillow. JPEG decoders differ in their rounding:
//! a JPEG file's pixels can be a step or two away from Pillow's (libjpeg-turbo's).
use mlx_rt::{Error, Result};

/// The most pixels of an image accepted, about Pillow's own limit before it refuses a file.
pub const MAX_PIXELS: usize = 1 << 27;

/// An image of 8-bit RGB pixels, row by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    /// `height * width * 3` bytes
    pub data: Vec<u8>,
}

/// Reads a PNG or JPEG file, upright as its EXIF orientation says.
pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        decode_jpeg(bytes)
    } else {
        Err(Error::new("an image that is neither PNG nor JPEG"))
    }
}

fn checked(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 || width.saturating_mul(height) > MAX_PIXELS {
        return Err(Error::new(format!("an image of {width} by {height} pixels")));
    }
    Ok(())
}

fn decode_png(bytes: &[u8]) -> Result<Rgb> {
    let failed = |e: png::DecodingError| Error::new(format!("PNG: {e}"));
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // palettes and fewer than 8 bits expanded, 16 bits cut to their high byte, as Pillow reads them
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(failed)?;
    let (width, height) = (reader.info().width as usize, reader.info().height as usize);
    checked(width, height)?;
    let mut buffer = vec![0; reader.output_buffer_size().ok_or_else(|| Error::new("PNG: too large"))?];
    let frame = reader.next_frame(&mut buffer).map_err(failed)?;
    buffer.truncate(frame.buffer_size());
    let channels = match reader.output_color_type() {
        (png::ColorType::Grayscale, png::BitDepth::Eight) => 1,
        (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => 2,
        (png::ColorType::Rgb, png::BitDepth::Eight) => 3,
        (png::ColorType::Rgba, png::BitDepth::Eight) => 4,
        other => return Err(Error::new(format!("PNG: pixels of {other:?} after expansion"))),
    };
    let stride = frame.line_size;
    let mut data = Vec::with_capacity(width * height * 3);
    for row in buffer.chunks(stride).take(height) {
        for pixel in row[..width * channels].chunks_exact(channels) {
            match channels {
                1 | 2 => data.extend_from_slice(&[pixel[0]; 3]),
                _ => data.extend_from_slice(&pixel[..3]),
            }
        }
    }
    let orientation = reader.info().exif_metadata.as_deref().and_then(exif_orientation);
    Ok(turned(Rgb { width, height, data }, orientation.unwrap_or(1)))
}

fn decode_jpeg(bytes: &[u8]) -> Result<Rgb> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(1 << 16)
        .set_max_height(1 << 16);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(bytes, options);
    decoder.decode_headers().map_err(|e| Error::new(format!("JPEG: {e:?}")))?;
    let info = decoder.info().ok_or_else(|| Error::new("JPEG: no frame"))?;
    let (width, height) = (info.width as usize, info.height as usize);
    checked(width, height)?;
    let data = decoder.decode().map_err(|e| Error::new(format!("JPEG: {e:?}")))?;
    if data.len() != width * height * 3 {
        return Err(Error::new("JPEG: not three channels"));
    }
    let orientation = decoder.exif().and_then(|exif| exif_orientation(exif));
    Ok(turned(Rgb { width, height, data }, orientation.unwrap_or(1)))
}

/// The orientation tag (0x0112) of the first directory of EXIF data that starts with its TIFF
/// header.
fn exif_orientation(exif: &[u8]) -> Option<u16> {
    let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let little = match exif.get(..4)? {
        [b'I', b'I', 42, 0] => true,
        [b'M', b'M', 0, 42] => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let b: [u8; 2] = exif.get(at..at + 2)?.try_into().ok()?;
        Some(if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b: [u8; 4] = exif.get(at..at + 4)?.try_into().ok()?;
        Some(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    };
    let directory = u32_at(4)? as usize;
    let entries = u16_at(directory)? as usize;
    (0..entries).find_map(|i| {
        let entry = directory + 2 + 12 * i;
        // a SHORT, one of it, kept in the entry itself
        (u16_at(entry)? == 0x0112 && u16_at(entry + 2)? == 3).then(|| u16_at(entry + 8)).flatten()
    })
}

/// The image upright: Pillow's `ImageOps.exif_transpose` for the eight orientations.
fn turned(image: Rgb, orientation: u16) -> Rgb {
    if !(2..=8).contains(&orientation) {
        return image;
    }
    let (w, h) = (image.width, image.height);
    let swapped = orientation >= 5;
    let (width, height) = if swapped { (h, w) } else { (w, h) };
    let mut data = Vec::with_capacity(image.data.len());
    for y in 0..height {
        for x in 0..width {
            // the pixel of the stored image shown at (x, y)
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let at = (sy * w + sx) * 3;
            data.extend_from_slice(&image.data[at..at + 3]);
        }
    }
    Rgb { width, height, data }
}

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

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's bicubic kernel (a = -0.5), support 2.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// For each output position, the first input position it reads and its weights in fixed point
/// (Pillow's `precompute_coeffs` and `normalize_coeffs_8bpc`).
fn coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    // multiplied by, not divided by the scale, as Pillow does: the last bit can differ
    let inverse = 1.0 / filter_scale;
    (0..output)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            // C's conversion to int: toward zero
            let min = ((center - support + 0.5) as i64).max(0) as usize;
            let max = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let weights: Vec<f64> = (min..max).map(|x| bicubic((x as f64 - center + 0.5) * inverse)).collect();
            let total: f64 = weights.iter().sum();
            let fixed = weights
                .iter()
                .map(|&w| {
                    let w = if total != 0.0 { w / total } else { w };
                    let scaled = w * (1u32 << PRECISION_BITS) as f64;
                    (if w < 0.0 { scaled - 0.5 } else { scaled + 0.5 }) as i32
                })
                .collect();
            (min, fixed)
        })
        .collect()
}

fn clip8(sum: i32) -> u8 {
    (sum >> PRECISION_BITS).clamp(0, 255) as u8
}

/// The image resized with Pillow's bicubic filter (`Image.resize(size, Image.BICUBIC)`).
pub fn resize(image: &Rgb, width: usize, height: usize) -> Rgb {
    let horizontal = width != image.width;
    let vertical = height != image.height;
    let rows = coefficients(image.height, height);
    // the horizontal pass, over the input rows the vertical pass reads
    let (first, last) = match vertical {
        true => (rows[0].0, rows[height - 1].0 + rows[height - 1].1.len()),
        false => (0, image.height),
    };
    let half = 1i32 << (PRECISION_BITS - 1);
    let (across, across_width) = match horizontal {
        false => (image.data[first * image.width * 3..last * image.width * 3].to_vec(), image.width),
        true => {
            let columns = coefficients(image.width, width);
            let mut out = Vec::with_capacity((last - first) * width * 3);
            for y in first..last {
                let row = &image.data[y * image.width * 3..(y + 1) * image.width * 3];
                for (min, weights) in &columns {
                    let mut sums = [half; 3];
                    for (i, &k) in weights.iter().enumerate() {
                        let pixel = &row[(min + i) * 3..(min + i) * 3 + 3];
                        for c in 0..3 {
                            sums[c] += pixel[c] as i32 * k;
                        }
                    }
                    out.extend(sums.map(clip8));
                }
            }
            (out, width)
        }
    };
    if !vertical {
        return Rgb { width: across_width, height: last - first, data: across };
    }
    let mut out = Vec::with_capacity(height * width * 3);
    for (min, weights) in &rows {
        for x in 0..across_width {
            let mut sums = [half; 3];
            for (i, &k) in weights.iter().enumerate() {
                let at = ((min - first + i) * across_width + x) * 3;
                for c in 0..3 {
                    sums[c] += across[at + c] as i32 * k;
                }
            }
            out.extend(sums.map(clip8));
        }
    }
    Rgb { width: across_width, height, data: out }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientations_turn_like_pillow() {
        // 3 by 2: a b c / d e f
        let image = Rgb { width: 3, height: 2, data: (0..6).flat_map(|v| [v, 0, 0]).collect() };
        let firsts = |image: Rgb| -> (usize, Vec<u8>) { (image.width, image.data.chunks(3).map(|p| p[0]).collect()) };
        assert_eq!(firsts(turned(image.clone(), 2)), (3, vec![2, 1, 0, 5, 4, 3]));
        assert_eq!(firsts(turned(image.clone(), 3)), (3, vec![5, 4, 3, 2, 1, 0]));
        assert_eq!(firsts(turned(image.clone(), 4)), (3, vec![3, 4, 5, 0, 1, 2]));
        assert_eq!(firsts(turned(image.clone(), 5)), (2, vec![0, 3, 1, 4, 2, 5]));
        // clockwise
        assert_eq!(firsts(turned(image.clone(), 6)), (2, vec![3, 0, 4, 1, 5, 2]));
        assert_eq!(firsts(turned(image.clone(), 7)), (2, vec![5, 2, 4, 1, 3, 0]));
        // counter-clockwise
        assert_eq!(firsts(turned(image.clone(), 8)), (2, vec![2, 5, 1, 4, 0, 3]));
    }
}
