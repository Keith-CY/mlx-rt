//! The experts left in files and read where they lie: no stack of a layer is in memory, and a
//! token's experts are computed from arrays over the pages of a file ([`mlx_rt::MappedPool`]).
//!
//! The stacks hold most of the model (13.5 GiB of Qwen4-35B-A3B's 31), and a token uses 8 of a
//! layer's 256 experts. The pages an expert is read from are the system's copy of the file, not
//! memory of the process; how many experts stay in use is a limit the caller sets
//! ([`ExpertFiles::limit`]), past which the experts used least recently are let go and their
//! pages given back to the system.
//!
//! # The files
//!
//! The arrays of a checkpoint do not start on page boundaries, which arrays over a file need.
//! The experts are written once to files of their own, one per layer (`layer-<n>.rows` in
//! [`ExpertFiles::dir`]), an expert's nine arrays one after the other
//! ([`mlx_rt::StoredArrays::pack_rows`]); a layer whose file is there is not written again.
//!
//! # The pass
//!
//! The picked experts are read on the host, so every layer evaluates what came before it. The
//! (token, expert) pairs are computed expert by expert, each expert's tokens in one product with
//! its matrices, and the outputs are summed as [`super::moe`] sums those of a prompt chunk.
use std::path::PathBuf;

use mlx_rt::{
    concatenate, Array, Dtype, Error, Linear, MappedPool, MappedRows, Params, Quantization, Result, StoredArrays,
};

use super::hyper::{fused, Fused};
use super::moe_kernel;

/// Where the experts' files are, and how much of them stays in use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertFiles {
    /// The directory of the files; made, and the files written, where they are missing.
    pub dir: PathBuf,
    /// The bytes of experts in use past which those used least recently are let go.
    pub limit: u64,
}

/// The files and the pool the layers of one model share.
pub(crate) struct MappedSource<'a> {
    files: &'a ExpertFiles,
    stored: &'a StoredArrays,
    pub(crate) pool: MappedPool,
}

impl<'a> MappedSource<'a> {
    pub(crate) fn new(files: &'a ExpertFiles, stored: &'a StoredArrays) -> Result<MappedSource<'a>> {
        std::fs::create_dir_all(&files.dir).map_err(|e| Error::new(format!("{}: {e}", files.dir.display())))?;
        Ok(MappedSource { files, stored, pool: MappedPool::new(files.limit) })
    }

    /// The experts of layer `layer`, whose stacks are under `stacks` in the checkpoint; the
    /// stacks' arrays are declared left alone.
    pub(crate) fn open(&self, stacks: &Params, names: &[&str; 3], layer: usize, experts: i32) -> Result<MappedStacks> {
        let mut schemes = Vec::new();
        let mut arrays = Vec::new();
        for name in names {
            let stack = stacks.sub(name);
            let scheme = stack.quantization()?;
            let Some(scheme @ Quantization::Affine { .. }) = scheme else {
                return Err(Error::new(format!(
                    "{}: experts are read from files when packed with biases only",
                    stack.path()
                )));
            };
            schemes.push(scheme);
            for piece in ["weight", "scales", "biases"] {
                arrays.push(format!("{}.{piece}", stack.path()));
            }
            stacks.ignore(name);
        }
        let file = self.files.dir.join(format!("layer-{layer}.rows"));
        if !file.exists() {
            let partial = file.with_extension("partial");
            let names: Vec<&str> = arrays.iter().map(String::as_str).collect();
            self.stored.pack_rows(&names, &partial)?;
            std::fs::rename(&partial, &file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
        }
        let rows = self.pool.open(&file)?;
        if rows.rows() != experts as usize || rows.names() != arrays {
            return Err(Error::new(format!("{} is not of this checkpoint's layer {layer}", file.display())));
        }
        Ok(MappedStacks { rows, schemes: [schemes[0], schemes[1], schemes[2]] })
    }
}

/// The experts of one layer.
pub(crate) struct MappedStacks {
    rows: MappedRows,
    schemes: [Quantization; 3],
}

impl MappedStacks {
    /// The picked experts' outputs summed by their weights, `[tokens, hidden]`: `x` is
    /// `[tokens, hidden]`, `experts` and `weights` `[tokens, k]`.
    pub(crate) fn forward(
        &self,
        x: &Array,
        experts: &Array,
        weights: &Array,
        fused_ops: &Fused,
        kernel: bool,
        dtype: Dtype,
    ) -> Result<Array> {
        let [tokens, k] = experts.shape()[..] else { return Err(Error::new("the picked experts are [tokens, k]")) };
        let hidden = x.shape()[1];
        let picks: Vec<u32> = experts.astype(Dtype::Uint32)?.reshape(&[-1])?.to_vec()?;
        // the pairs in the order of their experts, and where each pair is in that order
        let mut order: Vec<u32> = (0..picks.len() as u32).collect();
        order.sort_by_key(|&pair| picks[pair as usize]);
        let mut place = vec![0u32; picks.len()];
        for (at, &pair) in order.iter().enumerate() {
            place[pair as usize] = at as u32;
        }
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < order.len() {
            let expert = picks[order[start] as usize];
            let end = start + order[start..].iter().take_while(|&&pair| picks[pair as usize] == expert).count();
            let rows: Vec<i32> = order[start..end].iter().map(|&pair| (pair / k as u32) as i32).collect();
            let all = rows.len() == tokens as usize && rows.iter().enumerate().all(|(i, &row)| row == i as i32);
            let xs = match all {
                true => x.clone(),
                false => x.take(&Array::from_slice(&rows, &[rows.len() as i32])?, 0)?,
            };
            let pieces = self.rows.row(expert as usize)?;
            let layer = |stack: usize| {
                let piece = |i: usize| pieces[stack * 3 + i].clone();
                Linear::quantized(piece(0), piece(1), Some(piece(2)), None, self.schemes[stack])
            };
            let inner = fused(&fused_ops.swiglu, &[&layer(0)?.forward(&xs)?, &layer(1)?.forward(&xs)?])?;
            outputs.push(layer(2)?.forward(&inner)?);
            start = end;
        }
        let outputs = match outputs.len() {
            1 => outputs.remove(0),
            _ => concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?,
        };
        let weights = match weights.dtype() == Some(dtype) {
            true => weights.clone(),
            false => weights.astype(dtype)?,
        };
        let place = Array::from_slice(&place, &[place.len() as i32])?;
        match kernel && outputs.dtype() == Some(dtype) {
            true => moe_kernel::weighted_sum(&outputs, &weights, Some(&place), hidden),
            false => outputs
                .take(&place, 0)?
                .reshape(&[tokens, k, hidden])?
                .mul(&weights.expand_dims(-1)?)?
                .sum(Some(-2), false),
        }
    }
}
