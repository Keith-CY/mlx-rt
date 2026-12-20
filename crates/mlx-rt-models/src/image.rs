//! Image files for the vision towers: PNG and JPEG decoded to RGB bytes and turned upright, as
//! mlx-vlm's `load_image` reads them with Pillow (`mlx_vlm/utils.py`), and Pillow's bicubic resize.
//! What each model's processor does with the bytes after that is in its own module
//! (`gemma4::image`, `qwen4::image`).
//!
//! mlx-vlm reads a file with Pillow, turns it as its EXIF orientation says and converts it to RGB
//! (an alpha channel is dropped, grey and palette colours expanded). The resize here is Pillow's
//! (`libImaging/Resample.c` of Pillow 13.0.0): separable, the horizontal pass first unless the
//! height shrinks by more than twice what the width does, coefficients in fixed point with 22
//! fractional bits, so that its bytes are Pillow's bytes.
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

/// The rows `first..last` of the image resampled along their length to `width` pixels.
fn horizontal_pass(image: &Rgb, width: usize, first: usize, last: usize) -> Rgb {
    let half = 1i32 << (PRECISION_BITS - 1);
    let columns = coefficients(image.width, width);
    let mut out = Vec::with_capacity((last - first) * width * 3);
    for y in first..last {
        let row = &image.data[y * image.width * 3..(y + 1) * image.width * 3];
        for (min, weights) in &columns {
            let mut sums = [half; 3];
            for (i, &k) in weights.iter().enumerate() {
                let pixel = &row[(min + i) * 3..(min + i) * 3 + 3];
                for (sum, &value) in sums.iter_mut().zip(pixel) {
                    *sum += value as i32 * k;
                }
            }
            out.extend(sums.map(clip8));
        }
    }
    Rgb { width, height: last - first, data: out }
}

/// The image resampled along its columns by `rows`, the coefficients of each output row. The
/// image's first row is row `first` of the one the coefficients count in.
fn vertical_pass(image: &Rgb, rows: &[(usize, Vec<i32>)], first: usize) -> Rgb {
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut out = Vec::with_capacity(rows.len() * image.width * 3);
    for (min, weights) in rows {
        for x in 0..image.width {
            let mut sums = [half; 3];
            for (i, &k) in weights.iter().enumerate() {
                let at = ((min - first + i) * image.width + x) * 3;
                for (sum, &value) in sums.iter_mut().zip(&image.data[at..at + 3]) {
                    *sum += value as i32 * k;
                }
            }
            out.extend(sums.map(clip8));
        }
    }
    Rgb { width: image.width, height: rows.len(), data: out }
}

/// The image resized with Pillow's bicubic filter (`Image.resize(size, Image.BICUBIC)`), in two
/// passes whose result between them is rounded to bytes, in Pillow's order: along the rows, then
/// along the columns, but for an image whose height shrinks by more than twice what its width
/// does, which Pillow resamples along the columns first.
pub fn resize(image: &Rgb, width: usize, height: usize) -> Rgb {
    let horizontal = width != image.width;
    let vertical = height != image.height;
    let rows = coefficients(image.height, height);
    let shrinks = |from: usize, to: usize| from as i64 - to as i64;
    let vertical_first =
        shrinks(image.height, height) > 0 && shrinks(image.height, height) > 2 * shrinks(image.width, width);
    if vertical_first {
        let down = vertical_pass(image, &rows, 0);
        return match horizontal {
            true => horizontal_pass(&down, width, 0, height),
            false => down,
        };
    }
    // the horizontal pass, over the input rows the vertical pass reads
    let (first, last) = match vertical {
        true => (rows[0].0, rows[height - 1].0 + rows[height - 1].1.len()),
        false => (0, image.height),
    };
    let across = match horizontal {
        true => horizontal_pass(image, width, first, last),
        false => Rgb {
            width: image.width,
            height: last - first,
            data: image.data[first * image.width * 3..last * image.width * 3].to_vec(),
        },
    };
    match vertical {
        true => vertical_pass(&across, &rows, first),
        false => across,
    }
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
