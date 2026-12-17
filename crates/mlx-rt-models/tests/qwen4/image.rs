//! Image files prepared as mlx-vlm prepares them, against what `tools/qwen4/vision_reference.py`
//! recorded from mlx-vlm's image processor: for a processor of patches of 4 by 4 pixels merged
//! 2 by 2, between 1,024 and 4,096 pixels, the rows it makes of four PNG files (one whose sides it
//! rounds, one it enlarges to the least pixels, one it reduces to the most, one it leaves as it
//! is), with their grids and counts of soft tokens; and the sizes it picks for images of many
//! shapes with the real checkpoint's numbers.
use std::collections::HashMap;

use mlx_rt::{load_safetensors, Array};
use mlx_rt_models::qwen4::image::{decode, patch_rows, prepare, target_size, ImageOptions, Reader};
use mlx_rt_models::{ImageReader, ImageTokens};

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen4/reference/image.safetensors");

fn recorded() -> HashMap<String, Array> {
    load_safetensors(FILE).unwrap().0
}

/// The small processor of the reference.
fn small() -> ImageOptions {
    ImageOptions { min_pixels: 1024, max_pixels: 4096, ..ImageOptions::new(4, 2, 2) }
}

/// The published checkpoint's `preprocessor_config.json`.
const PUBLISHED: &str = r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16,
    "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen4VLProcessor", "image_processor_type": "Qwen2VLImageProcessorFast"}"#;

#[test]
fn prepared_images_match_the_processor() {
    let recorded = recorded();
    let options = small();
    let tokens = ImageTokens { image: 250, begin: 249, end: 251 };
    let reader = Reader::new(options.clone(), tokens);
    assert_eq!(reader.tokens(), tokens);
    let mut sizes = Vec::new();
    for index in 0..4 {
        let file = recorded[&format!("file.{index}")].to_vec::<u8>().unwrap();
        let source = decode(&file).unwrap();
        let prepared = prepare(&source, &options).unwrap();
        let grid = recorded[&format!("grid.{index}")].to_vec::<i32>().unwrap();
        assert_eq!(vec![1, prepared.height as i32 / 4, prepared.width as i32 / 4], grid, "image {index}: the grid");
        let expected = recorded[&format!("tokens.{index}")].to_vec::<i32>().unwrap()[0];
        assert_eq!(prepared.soft_tokens as i32, expected, "image {index}: the soft tokens");
        let rows = &recorded[&format!("rows.{index}")];
        assert_eq!(rows.shape(), vec![grid[1] * grid[2], 3 * 2 * 4 * 4]);
        assert_eq!(patch_rows(&prepared, &options), rows.to_vec::<f32>().unwrap(), "image {index}: bit for bit");

        // the same through the registry's reader
        let read = reader.prepare(&file).unwrap();
        assert_eq!(
            (read.height, read.width, read.soft_tokens),
            (prepared.height, prepared.width, prepared.soft_tokens)
        );
        assert_eq!(read.pixels, prepared.pixels);
        sizes.push(((source.height, source.width), (prepared.height, prepared.width)));
    }
    // rounded, enlarged, reduced, left as it is
    assert_eq!(sizes, [((61, 45), (64, 48)), ((16, 20), (32, 40)), ((120, 200), (48, 80)), ((48, 64), (48, 64))]);
}

#[test]
fn sizes_match_the_processor() {
    let sizes = recorded()["sizes"].to_vec::<i32>().unwrap();
    let options = ImageOptions::new(16, 2, 2).with_preprocessor_config(PUBLISHED).unwrap();
    assert_eq!(sizes.len(), 4 * 28);
    for row in sizes.chunks(4) {
        let (height, width) = (row[0] as usize, row[1] as usize);
        let got = target_size(height, width, 32, 65536, 16777216).unwrap_or((0, 0));
        assert_eq!(got, (row[2] as usize, row[3] as usize), "an image of {height} by {width}");
        assert_eq!(options.target_size(height, width).unwrap_or((0, 0)), got);
    }
}

#[test]
fn preprocessor_config_is_read() {
    let options = ImageOptions::new(14, 2, 2);
    assert_eq!((options.min_pixels, options.max_pixels), (3136, 1003520));
    let read = options.clone().with_preprocessor_config(PUBLISHED).unwrap();
    assert_eq!((read.patch, read.merge, read.temporal_patch), (16, 2, 2));
    assert_eq!((read.min_pixels, read.max_pixels), (65536, 16777216));
    assert_eq!((read.mean, read.std, read.rescale), ([0.5; 3], [0.5; 3], (1.0f64 / 255.0) as f32));
    assert_eq!(read.soft_token_cap, None);

    // `min_pixels` and `max_pixels` win over `size`, and a processor_config.json's entry is read
    let text = r#"{"image_processor": {"size": {"longest_edge": 4096, "shortest_edge": 1024}, "max_pixels": 2048,
        "image_mean": [0.25, 0.5, 0.75], "rescale_factor": 0.5, "do_normalize": true, "resample": 3}}"#;
    let read = options.clone().with_preprocessor_config(text).unwrap();
    assert_eq!((read.min_pixels, read.max_pixels, read.mean, read.rescale), (1024, 2048, [0.25, 0.5, 0.75], 0.5));

    for refused in [
        r#"{"do_normalize": false}"#,
        r#"{"do_rescale": false}"#,
        r#"{"do_resize": false}"#,
        r#"{"do_convert_rgb": false}"#,
        r#"{"resample": 2}"#,
        r#"{"image_mean": [0.5, 0.5]}"#,
        r#"{"image_std": [0.5, 0.0, 0.5]}"#,
        r#"{"patch_size": 0}"#,
        r#"{"min_pixels": 4096, "max_pixels": 1024}"#,
    ] {
        assert!(options.clone().with_preprocessor_config(refused).is_err(), "{refused}");
    }
}

/// A cap on the soft tokens holds every image to it, and leaves the sizes of those within it as
/// the processor picks them.
#[test]
fn a_cap_on_soft_tokens_holds() {
    let published = ImageOptions::new(16, 2, 2).with_preprocessor_config(PUBLISHED).unwrap();
    let capped = published.clone().with_soft_token_cap(1024);
    // within the cap: the processor's sizes
    for (height, width) in [(480, 640), (1024, 1024), (224, 224), (10, 10), (272, 400)] {
        assert_eq!(capped.target_size(height, width).unwrap(), published.target_size(height, width).unwrap());
    }
    // over it: as the processor reduces an image to 1,024 blocks of 32 by 32 pixels
    assert_eq!(capped.target_size(1080, 1920).unwrap(), target_size(1080, 1920, 32, 65536, 1 << 20).unwrap());
    assert_eq!(capped.target_size(1080, 1920).unwrap(), (768, 1344));
    assert_eq!(capped.target_size(6000, 8000).unwrap(), (864, 1152));

    // every shape, at caps down to one token, the checkpoint's least pixels (64 tokens) included
    for cap in [1, 2, 3, 16, 63, 64, 65, 100, 256, 1024, 16384, 100000] {
        let capped = published.clone().with_soft_token_cap(cap);
        for height in [1, 10, 31, 33, 100, 255, 256, 257, 700, 1000, 3000, 6000] {
            for width in [1, 10, 30, 48, 100, 256, 300, 720, 1000, 2000, 5000, 9000] {
                if height.max(width) > 200 * height.min(width) {
                    assert!(capped.target_size(height, width).is_err());
                    continue;
                }
                let (h, w) = capped.target_size(height, width).unwrap();
                assert!(h >= 32 && w >= 32 && h % 32 == 0 && w % 32 == 0, "{height} by {width} to {h} by {w}");
                let tokens = (h / 32) * (w / 32);
                assert!(tokens <= cap, "{height} by {width} at a cap of {cap}: {h} by {w}, {tokens} tokens");
                if cap >= 16384 {
                    assert_eq!((h, w), published.target_size(height, width).unwrap());
                }
            }
        }
    }
    assert_eq!(published.with_soft_token_cap(0).soft_token_cap, Some(1));
}
