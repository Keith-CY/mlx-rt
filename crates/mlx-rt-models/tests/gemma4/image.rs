//! Image files read and prepared as mlx-vlm reads and prepares them, against what
//! `tools/gemma4/vision_reference.py` recorded from Pillow and mlx-vlm's image processor: the pixels of
//! a random image of 61 by 45 pixels as PNG files in four modes and as JPEG files (one with an EXIF
//! orientation), bicubic resizes of it to sizes smaller, larger and mixed, the processor's pixels
//! for a budget of 16 soft tokens, and the sizes it picks for images of many shapes at the real
//! budget of 280.
use std::collections::HashMap;

use mlx_rt::{load_safetensors, Array};
use mlx_rt_models::gemma4::image::{decode, prepare, resize, target_size, ImageOptions, Rgb};

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gemma4/reference/image.safetensors");

fn recorded() -> HashMap<String, Array> {
    load_safetensors(FILE).unwrap().0
}

/// An `[height, width, 3]` array of bytes as an image.
fn rgb(array: &Array) -> Rgb {
    let shape = array.shape();
    Rgb { width: shape[1] as usize, height: shape[0] as usize, data: array.to_vec::<u8>().unwrap() }
}

fn largest_difference(a: &Rgb, b: &Rgb) -> u8 {
    assert_eq!((a.width, a.height), (b.width, b.height), "sizes");
    a.data.iter().zip(&b.data).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}

#[test]
fn png_files_read_as_pillow_reads_them() {
    let recorded = recorded();
    for name in ["rgb.png", "rgba.png", "grey.png", "palette.png"] {
        let file = recorded[&format!("file.{name}")].to_vec::<u8>().unwrap();
        let got = decode(&file).unwrap();
        assert_eq!(got, rgb(&recorded[&format!("read.{name}")]), "{name}");
    }
}

/// JPEG decoders round differently: within a few steps of Pillow's, and turned the same way.
#[test]
fn jpeg_files_read_close_to_pillow() {
    let recorded = recorded();
    for name in ["photo.jpg", "turned.jpg"] {
        let file = recorded[&format!("file.{name}")].to_vec::<u8>().unwrap();
        let got = decode(&file).unwrap();
        let expected = rgb(&recorded[&format!("read.{name}")]);
        let difference = largest_difference(&got, &expected);
        let mean = got.data.iter().zip(&expected.data).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>()
            / got.data.len() as f64;
        println!("{name}: {} by {}, bytes within {difference}, {mean:.3} on average", got.width, got.height);
        assert!(difference <= 8 && mean <= 1.0, "{name}: off by {difference}, {mean} on average");
    }
}

#[test]
fn bicubic_resizes_match_pillow() {
    let recorded = recorded();
    let source = rgb(&recorded["rgb"]);
    let mut sizes = 0;
    for (name, expected) in recorded.iter().filter(|(name, _)| name.starts_with("resized.")) {
        let expected = rgb(expected);
        let got = resize(&source, expected.width, expected.height);
        assert_eq!(largest_difference(&got, &expected), 0, "{name}");
        sizes += 1;
    }
    assert_eq!(sizes, 5);
}

#[test]
fn prepared_pixels_match_the_processor() {
    let recorded = recorded();
    let options = ImageOptions { patch: 4, pooling: 3, soft_tokens: 16, rescale: 0.00392156862745098_f64 as f32 };
    let prepared = prepare(&rgb(&recorded["rgb"]), &options).unwrap();
    let expected = &recorded["prepared"];
    assert_eq!(vec![3, prepared.height as i32, prepared.width as i32], expected.shape());
    assert_eq!(prepared.pixels, expected.to_vec::<f32>().unwrap(), "the pixels, bit for bit");
    assert_eq!(prepared.soft_tokens as i32, recorded["prepared.tokens"].to_vec::<i32>().unwrap()[0]);
}

#[test]
fn sizes_match_the_processor() {
    let sizes = recorded()["sizes"].to_vec::<i32>().unwrap();
    for row in sizes.chunks(4) {
        let (height, width) = (row[0] as usize, row[1] as usize);
        let got = target_size(height, width, 16, 280 * 9, 3).unwrap_or((0, 0));
        assert_eq!(got, (row[2] as usize, row[3] as usize), "an image of {height} by {width}");
    }
}

#[test]
fn processor_config_is_read() {
    let options = ImageOptions { patch: 16, pooling: 3, soft_tokens: 280, rescale: 1.0 / 255.0 };
    let text = r#"{"image_processor": {"do_normalize": false, "do_rescale": true, "do_resize": true,
        "max_soft_tokens": 140, "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
        "rescale_factor": 0.00392156862745098}}"#;
    let read = options.clone().with_processor_config(text).unwrap();
    assert_eq!(read.soft_tokens, 140);
    assert_eq!(read.rescale, 0.00392156862745098_f64 as f32);
    assert!(options.with_processor_config(r#"{"image_processor": {"do_normalize": true}}"#).is_err());
}
