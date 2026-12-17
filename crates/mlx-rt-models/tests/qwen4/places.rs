//! The rotary encoding on three axes ([`mlx_rt_models::qwen4::places`]) and the places a batch
//! gives an image's tokens and the text after it ([`mlx_rt::serve::Placement`]).
//!
//! Turned from the sines and cosines, tokens with one place on all axes come out as MLX's rotary
//! kernel turns them, within the rounding of the element type; tokens of an image are checked
//! against the angles written out pair by pair.
use std::sync::Arc;

use mlx_rt::serve::{Batch, BatchSequence, Placement};
use mlx_rt::{random, Array, Dtype, Result};
use mlx_rt_models::qwen4::places::Rotary;

fn normal(shape: &[i32], dtype: Dtype, seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?.astype(dtype)
}

fn worst(a: &Array, b: &Array) -> Result<f32> {
    let (a, b) = (a.astype(Dtype::Float32)?.to_vec_f32()?, b.astype(Dtype::Float32)?.to_vec_f32()?);
    assert_eq!(a.len(), b.len());
    Ok(a.iter().zip(&b).fold(0f32, |worst, (x, y)| worst.max((x - y).abs())))
}

#[test]
fn one_place_on_all_axes_turns_as_the_kernel_does() -> Result<()> {
    // the real model's: 64 of a head's 256 features, sections of 11, 11 and 10 pairs
    let rotary = Rotary::new(64, 10_000_000.0, Some([11, 11, 10]))?;
    // An angle is a float32 product of a place and a rate, and the two sides need not round the
    // rates' exponential alike: the angles may differ by some of their last bits, which at place
    // 4,095 are thousandths of a radian and at place 262,143 hundredths.
    for (places, float32, bfloat16) in [(vec![0, 1, 7, 300, 4_095], 4e-3, 0.0625), (vec![70_000, 262_143], 0.25, 0.25)]
    {
        let rows = places.len() as i32;
        let at = Array::from_i32(&places, &[rows])?;
        let axes = Array::from_i32(&places.iter().flat_map(|&p| [p; 3]).collect::<Vec<_>>(), &[rows, 3])?;
        for (dtype, allowed) in [(Dtype::Float32, float32), (Dtype::Bfloat16, bfloat16)] {
            let x = normal(&[rows, 4, 256], dtype, 3)?;
            let kernel = rotary.turn(&x, &at, None, 1.0)?;
            let written = rotary.turn(&x, &at, Some(&axes), 1.0)?;
            assert_eq!(written.shape(), kernel.shape());
            assert_eq!(written.dtype(), kernel.dtype());
            let off = worst(&kernel, &written)?;
            println!("{dtype:?} up to place {}: within {off}", places[places.len() - 1]);
            assert!(off <= allowed, "{dtype:?}: off by {off} (allowed {allowed})");
        }
    }
    Ok(())
}

#[test]
fn each_pair_turns_by_the_place_on_its_axis() -> Result<()> {
    let (dims, base, sections) = (16, 10_000.0f32, [3, 3, 2]);
    let rotary = Rotary::new(dims, base, Some(sections))?;
    let place = [5, 9, 2];
    let x = normal(&[1, 2, 20], Dtype::Float32, 11)?;
    let turned = rotary.turn(&x, &Array::from_i32(&[5], &[1])?, Some(&Array::from_i32(&place, &[1, 3])?), 1.0)?;
    let (before, after) = (x.to_vec_f32()?, turned.to_vec_f32()?);
    let pairs = (dims / 2) as usize;
    // pairs 1, 4 and 7 take the row, 2 and 5 the column, the others the first axis
    let axis = [0, 1, 2, 0, 1, 2, 0, 1];
    for head in 0..2 {
        let row = |values: &[f32], i: usize| values[head * 20 + i];
        for pair in 0..pairs {
            let angle = place[axis[pair]] as f32 * (-(pair as f32) * (base.ln() / pairs as f32)).exp();
            let (a, b) = (row(&before, pair), row(&before, pair + pairs));
            assert!((row(&after, pair) - (a * angle.cos() - b * angle.sin())).abs() < 1e-5, "pair {pair}");
            assert!((row(&after, pair + pairs) - (a * angle.sin() + b * angle.cos())).abs() < 1e-5, "pair {pair}");
        }
        // the features past the encoding's are left as they were
        for i in dims as usize..20 {
            assert_eq!(row(&after, i), row(&before, i));
        }
    }
    Ok(())
}

#[test]
fn sections_that_do_not_fill_the_pairs_are_refused() {
    assert!(Rotary::new(64, 10_000.0, Some([11, 11, 11])).is_err());
    assert!(Rotary::new(64, 10_000.0, None).is_ok());
}

/// An image of 2 rows by 3 columns at positions 4 to 9 of a prompt: its tokens are at 4 on the
/// first axis, 4 plus the row and 4 plus the column on the others, and the text after it goes on
/// from 4 + 3, the larger of its sides.
#[test]
fn a_batch_places_an_image_and_the_text_after_it() -> Result<()> {
    let offsets: Arc<[[i32; 3]]> = (0..2).flat_map(|row| (0..3).map(move |column| [0, row, column])).collect();
    let image = Placement { start: 4, offsets, advance: 3 };
    let tokens: Vec<u32> = (0..12).collect();
    let table = [0u32, 1];

    let mut whole = Batch::new(8);
    whole.push(BatchSequence {
        tokens: &tokens,
        position: 0,
        table: &table,
        slot: 0,
        fresh: true,
        sample: true,
        bidirectional: &[],
    })?;
    assert_eq!(whole.places()?.to_vec_i32()?, whole.positions()?.to_vec_i32()?);
    assert!(whole.place_axes()?.is_none());

    let mut placed = Batch::new(8);
    placed.push(BatchSequence {
        tokens: &tokens,
        position: 0,
        table: &table,
        slot: 0,
        fresh: true,
        sample: true,
        bidirectional: &[],
    })?;
    placed.set_placements(0, std::slice::from_ref(&image))?;
    assert_eq!(placed.positions()?.to_vec_i32()?, (0..12).collect::<Vec<_>>());
    assert_eq!(placed.places()?.to_vec_i32()?, vec![0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8]);
    let axes = placed.place_axes()?.expect("an image in the step").to_vec_i32()?;
    assert_eq!(&axes[..12], &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
    assert_eq!(&axes[12..30], &[4, 4, 4, 4, 4, 5, 4, 4, 6, 4, 5, 4, 4, 5, 5, 4, 5, 6]);
    assert_eq!(&axes[30..], &[7, 7, 7, 8, 8, 8]);
    assert_eq!(placed.place(0, 6), [4, 4, 6]);
    assert_eq!(placed.place(0, 11), [8, 8, 8]);

    // a later step of the same sequence: text only, moved by the image before it
    let mut later = Batch::new(8);
    later.push(BatchSequence {
        tokens: &tokens[10..],
        position: 10,
        table: &table,
        slot: 0,
        fresh: false,
        sample: true,
        bidirectional: &[],
    })?;
    later.set_placements(0, std::slice::from_ref(&image))?;
    assert_eq!(later.places()?.to_vec_i32()?, vec![7, 8]);
    assert!(later.place_axes()?.is_none());
    assert_eq!(later.place(0, 5), [4, 4, 5]);

    // a step that ends inside the image, and the one that goes on from there
    let mut split = Batch::new(8);
    split.push(BatchSequence {
        tokens: &tokens[..6],
        position: 0,
        table: &table,
        slot: 0,
        fresh: true,
        sample: false,
        bidirectional: &[],
    })?;
    split.set_placements(0, std::slice::from_ref(&image))?;
    assert_eq!(split.places()?.to_vec_i32()?, vec![0, 1, 2, 3, 4, 4]);
    assert_eq!(&split.place_axes()?.expect("an image in the step").to_vec_i32()?[12..], &[4, 4, 4, 4, 4, 5]);
    let mut rest = Batch::new(8);
    rest.push(BatchSequence {
        tokens: &tokens[6..],
        position: 6,
        table: &table,
        slot: 0,
        fresh: false,
        sample: true,
        bidirectional: &[],
    })?;
    rest.set_placements(0, std::slice::from_ref(&image))?;
    assert_eq!(rest.places()?.to_vec_i32()?, vec![4, 4, 4, 4, 7, 8]);
    assert_eq!(
        &rest.place_axes()?.expect("an image in the step").to_vec_i32()?[..12],
        &[4, 4, 6, 4, 5, 4, 4, 5, 5, 4, 5, 6]
    );
    Ok(())
}
