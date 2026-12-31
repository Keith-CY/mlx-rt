//! The n-gram layer: every position reads rows of a large hashed table by its token and the
//! tokens before it, and adds a gated projection of them to the hyper state.
//!
//! After `Qwen4ExpNGramEmbedding` and `Qwen4ExpPLELayer` of the reference implementation
//! (mlx-vlm, `mlx_vlm/models/qwen4_exp/language.py`; MIT license, Copyright Prince Canuma and
//! contributors, https://github.com/Blaizzy/mlx-vlm).
//!
//! The table stays in the checkpoint's files: it is most of the checkpoint's bytes, and a token
//! reads a few rows of it. The rows of a step are hashed on the host from the step's token ids
//! and read through a [`RowTable`] before the step's graph is built, which is why the model asks
//! for the ids on the host ([`BatchModel::reads_token_ids`](mlx_rt::serve::BatchModel::reads_token_ids))
//! and for the tokens before each span ([`BatchModel::history`](mlx_rt::serve::BatchModel::history)).
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::{Batch, CacheView};
use mlx_rt::{
    concatenate, conv1d, dequantize, Array, CacheUse, Dtype, Error, Linear, Parameters, Params, Quantization, Result,
    RowTable, StoredArrays,
};

use super::config::Config;
use super::hash::NgramHash;
use super::hyper::{fused, Fused, Norm};
use super::load::Layout;

/// The most rows of one call that are unpacked on the host ([`RowTable::take_on_host`]): a
/// decoding step's and a short piece's, where it saves the graph a few small operations. More
/// are unpacked on the GPU with the step.
const HOST_ROWS: usize = 4096;

/// How a model's n-gram tables are read from the files.
#[derive(Clone, Debug)]
pub struct TableOptions {
    /// Rows a table keeps in memory after reading them ([`RowTable::with_cache`]), rounded up to
    /// a power of two; 0 keeps none. A row of Qwen4-35B-A3B's table is 80 bytes in the files, so
    /// the default of 2^21 rows is about 184 MiB when full.
    pub cache_rows: usize,
    /// The most threads that read at once when rows have to come from the disk
    /// ([`RowTable::with_readers`]): 16 by default.
    pub readers: usize,
    /// A file with the table stored one record per row ([`RowTable::write_records`]), read in
    /// place of the checkpoint's arrays: one read per row instead of one per stored array. Its
    /// rows are the checkpoint's, bit for bit. None by default.
    pub records: Option<PathBuf>,
    /// Whether rows are read through the system's file cache (the default). Without it
    /// ([`RowTable::without_file_cache`]) a long prompt's rows do not fill gigabytes of file
    /// cache; of use with a row cache only.
    pub file_cache: bool,
    /// Where the tables opened with these options are listed, for whoever loads the model to ask
    /// how their row caches are used ([`TableUse::get`]). None by default.
    pub watch: Option<TableUse>,
}

/// The tables of the models loaded with it in their [`TableOptions`]: how their row caches have
/// been used, from any thread.
#[derive(Clone, Default)]
pub struct TableUse(Arc<Mutex<Vec<Arc<RowTable>>>>);

impl TableUse {
    pub fn new() -> TableUse {
        TableUse::default()
    }

    /// The use of the row cache of every table that has one, in the order they were opened.
    pub fn get(&self) -> Vec<CacheUse> {
        self.0.lock().map(|tables| tables.iter().filter_map(|table| table.cache_use()).collect()).unwrap_or_default()
    }
}

impl std::fmt::Debug for TableUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TableUse")
    }
}

impl Default for TableOptions {
    fn default() -> TableOptions {
        TableOptions { cache_rows: 1 << 21, readers: 16, records: None, file_cache: true, watch: None }
    }
}

/// The hashed table of one layer, in the checkpoint's files.
pub struct Table {
    rows: Arc<RowTable>,
    hash: NgramHash,
    /// The values of a row
    width: i32,
    /// The element type the stored scales of a packed table have: rows wanted in that type can
    /// be unpacked on the host
    scales: Option<Dtype>,
    /// Optional shared FP32 multiplier (`ngram_embedding.weight_scale`, used by FP8->4-bit NVFP4 conversions)
    weight_scale: Option<f32>,
}

impl Table {
    /// The parts the table under `path` is stored in, and the rows of each: equal parts
    /// (`shards.{i}`), or in the layout of mlx-lm one part per hash head (`{head}`).
    pub(crate) fn parts(
        path: &str,
        config: &Config,
        hash: &NgramHash,
        layout: Layout,
    ) -> Result<(Vec<String>, Vec<u64>)> {
        Ok(match layout {
            Layout::Vlm => {
                let divisor = config.ngram_vocab_divisor as u64;
                let total = hash.rows().div_ceil(divisor) * divisor;
                let parts = config.ngram_parts as u64;
                if parts > total {
                    return Err(Error::new("config.json: more parts than the n-gram table has rows"));
                }
                (0..parts).map(|i| (format!("{path}.shards.{i}"), total / parts + u64::from(i < total % parts))).unzip()
            }
            Layout::Lm => hash.sizes().iter().enumerate().map(|(head, &rows)| (format!("{path}.{head}"), rows)).unzip(),
        })
    }

    /// The `order`-th table of the model, stored under `path` in `stored`: in equal parts
    /// (`shards.{i}`), or in the layout of mlx-lm one part per hash head (`{head}`), whose rows
    /// are as many as the head's prime. `params` is the checkpoint, for how the table is packed.
    pub(crate) fn open(
        stored: &StoredArrays,
        params: &Params,
        path: &str,
        config: &Config,
        order: usize,
        layout: Layout,
        options: &TableOptions,
    ) -> Result<Table> {
        let hash = NgramHash::new(config, order);
        let width = config.table_embed_dim / config.table_heads();
        let (names, expected) = Table::parts(path, config, &hash, layout)?;
        for (name, rows) in names.iter().zip(&expected) {
            match stored.describe(&format!("{name}.weight")) {
                Some((_, shape)) if shape.first() == Some(&(*rows as usize)) => {}
                Some((_, shape)) => {
                    return Err(Error::new(format!(
                        "{name}.weight has shape {shape:?}, and the configuration {rows} rows"
                    )))
                }
                None => return Err(Error::new(format!("the checkpoint has no array named {name}.weight"))),
            }
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let scales = stored.describe(&format!("{}.scales", names[0])).map(|(dtype, _)| dtype);
        let scheme = match scales {
            Some(_) => {
                let scheme = params.sub(names[0]).quantization()?.ok_or_else(|| {
                    Error::new(format!("{} has scales, and no quantization was declared for it", names[0]))
                })?;
                for name in &names[1..] {
                    if params.sub(name).quantization()? != Some(scheme) {
                        return Err(Error::new(format!("{name} is not packed as {} is", names[0])));
                    }
                }
                Some(scheme)
            }
            None => None,
        };
        let rows = match (&options.records, scheme) {
            // the same rows, one record each, from a file written from this table
            (Some(records), scheme) => StoredArrays::open(&[records])?.record_table(&names, scheme)?,
            (None, Some(scheme)) => stored.quantized_table(&names, scheme)?,
            (None, None) => {
                let arrays: Vec<String> = names.iter().map(|name| format!("{name}.weight")).collect();
                stored.table(&arrays.iter().map(String::as_str).collect::<Vec<_>>())?
            }
        };
        if rows.row_shape() != [width] {
            return Err(Error::new(format!("{path} has rows of shape {:?}, not [{width}]", rows.row_shape())));
        }
        if rows.rows() != expected.iter().sum::<u64>() {
            return Err(Error::new(format!(
                "{path} has {} rows, and the configuration {}",
                rows.rows(),
                expected.iter().sum::<u64>()
            )));
        }
        // the model's weights were read before the first row is: the file cache has none of them
        let mut rows = rows.with_readers(options.readers.max(1)).with_cache(options.cache_rows).expecting_slow_reads();
        if !options.file_cache {
            rows = rows.without_file_cache()?;
        }
        let rows = Arc::new(rows);
        if let Some(watch) = &options.watch {
            if let Ok(mut tables) = watch.0.lock() {
                tables.push(Arc::clone(&rows));
            }
        }
        let weight_scale = match params.sub(path).take_optional("weight_scale") {
            Some(arr) => {
                let vals: Vec<f32> = arr.astype(Dtype::Float32)?.reshape(&[-1])?.to_vec()?;
                vals.first().copied()
            }
            None => None,
        };
        Ok(Table { rows, hash, width, scales, weight_scale })
    }

    pub fn hash(&self) -> &NgramHash {
        &self.hash
    }

    /// The values of a row.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// The bytes of the table in the files, none of which are held in memory.
    pub fn bytes(&self) -> u64 {
        self.rows.rows() * self.rows.row_bytes() as u64
    }

    /// The rows `rows` read from the files and unpacked into `dtype`: `[rows, width]`. A packed
    /// table is unpacked with its scales and biases in `dtype`, as a table loaded with its arrays
    /// in that type would be.
    pub fn take(&self, rows: &[u64], dtype: Dtype) -> Result<Array> {
        let out = if rows.len() <= HOST_ROWS && self.scales == Some(dtype) {
            // the same values, unpacked here: nothing of it is left for the step's graph
            self.rows.take_on_host(rows)?
        } else {
            let read = self.rows.read(rows)?;
            let scheme: Option<Quantization> = self.rows.quantization();
            let (weight, scales, biases) = read.arrays()?;
            let typed = |array: Array| match array.dtype() == Some(dtype) {
                true => Ok(array),
                false => array.astype(dtype),
            };
            match (scheme, scales) {
                (Some(scheme), Some(scales)) => {
                    let biases = biases.map(typed).transpose()?;
                    dequantize(&weight, &typed(scales)?, biases.as_ref(), scheme)?
                }
                _ => typed(weight)?,
            }
        };
        match self.weight_scale {
            Some(ws) => out.astype(Dtype::Float32)?.mul(&Array::scalar(ws)?)?.astype(dtype),
            None => Ok(out),
        }
    }

    /// Has the rows of `tokens` read ahead, on the table's own threads, and returns at once:
    /// `before` has the tokens just before the first, as [`NgramHash::rows_of`] takes them. With
    /// a row cache the rows are in it when a step asks for them, as far as they fit.
    pub fn read_ahead(&self, before: &[u32], tokens: &[u32]) {
        let mut rows = Vec::new();
        self.hash.rows_of(before, tokens, &mut rows);
        rows.sort_unstable();
        rows.dedup();
        drop(self.rows.prefetch(&rows));
    }

    /// Writes the table one record per row into `file` ([`RowTable::write_records`]): a file as
    /// large as the table, which [`TableOptions::records`] then reads the rows from, one read a
    /// row instead of one per stored array.
    pub fn write_records(&self, file: &std::path::Path) -> Result<()> {
        self.rows.write_records(file)
    }

    /// How the table's row cache has been used; `None` without one.
    pub fn cache_use(&self) -> Option<CacheUse> {
        self.rows.cache_use()
    }
}

/// The n-gram layer of a decoder layer.
pub struct Ple {
    pub table: Table,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: Norm,
    norm_query: Norm,
    norm_conv: Norm,
    /// `[wide, kernel, 1]`: one filter per feature of the hyper state
    conv: Array,
    /// How far apart the convolution's taps are, in positions
    dilation: i32,
    /// The earlier inputs the convolution looks back over
    steps: i32,
    streams: i32,
    hidden: i32,
    embed_dim: i32,
    /// `sqrt(hidden)`
    root: Array,
    dtype: Dtype,
    fused: Fused,
}

impl Ple {
    pub(crate) fn load(
        params: &Params,
        table: Table,
        config: &Config,
        dtype: Dtype,
        layout: Layout,
        fused: &Fused,
    ) -> Result<Ple> {
        let (wide, hidden) = (config.wide(), config.hidden_size);
        let norm = |name: &str| Norm::load(&params.sub(name), wide, Some(hidden), config.norm_eps, layout, fused);
        let conv = params.take("conv1d.weight")?;
        if conv.shape() != [wide, config.table_conv_kernel, 1] {
            return Err(Error::new(format!(
                "{}.conv1d.weight has shape {:?}, not [{wide}, {}, 1]",
                params.path(),
                conv.shape(),
                config.table_conv_kernel
            )));
        }
        Ok(Ple {
            table,
            key_proj: Linear::load(&params.sub("key_proj"))?,
            value_proj: Linear::load(&params.sub("value_proj"))?,
            norm_key: norm("norm_key")?,
            norm_query: norm("norm_query")?,
            norm_conv: norm("norm_conv")?,
            conv,
            dilation: config.ngram_size,
            steps: (config.table_conv_kernel - 1) * config.ngram_size,
            streams: config.streams,
            hidden,
            embed_dim: config.table_embed_dim,
            root: Array::scalar((hidden as f64).sqrt() as f32)?.astype(dtype)?,
            dtype,
            fused: fused.clone(),
        })
    }

    /// The shape of the layer's state for one sequence: the convolution's last inputs.
    pub(crate) fn state_shape(&self) -> Vec<i32> {
        vec![self.steps.max(1), self.streams * self.hidden]
    }

    /// The table's rows for every token of the batch, `[tokens, embed_dim]`: hashed from the
    /// tokens on the host and read from the files here, before anything is computed.
    pub fn embed(&self, batch: &Batch) -> Result<Array> {
        let tokens = batch.token_ids();
        let hash = &self.table.hash;
        let mut rows = Vec::with_capacity(tokens.len() * hash.heads());
        for (i, span) in batch.spans().iter().enumerate() {
            hash.rows_of(batch.history(i), &tokens[span.start..span.start + span.len], &mut rows);
        }
        self.table.take(&rows, self.dtype)?.reshape(&[tokens.len() as i32, self.embed_dim])
    }

    /// What the layer adds to the hyper state `h`, `[tokens, streams * hidden]`, for the tokens
    /// of `batch`; the convolution's state is the batch's cache entry `layer`.
    pub fn forward_batch(&self, h: &Array, batch: &Batch, cache: &mut CacheView<'_>, layer: usize) -> Result<Array> {
        let embedded = self.embed(batch)?;
        let split = [self.streams, self.hidden];
        let keys = self.norm_key.forward(&self.key_proj.forward(&embedded)?)?;
        let values = self.value_proj.forward(&embedded)?;
        let queries = self.norm_query.forward(h)?;
        // one gate per stream: how well the table's key matches the stream
        let gate = keys.mul(&queries)?.unflatten(-1, &split)?.sum(Some(-1), true)?.div(&self.root)?;
        let gated = fused(&self.fused.table_gate, &[&gate, &values.expand_dims(-2)?])?.flatten(-2, -1)?;
        let normed = self.norm_conv.forward(&gated)?;
        let mixed = self.convolve(&normed, batch, cache, layer)?;
        fused(&self.fused.add_silu, &[&gated, &mixed])
    }

    /// The causal convolution over the positions of each sequence, `x` `[tokens, wide]`: every
    /// span after the inputs its sequence kept, which are updated, and kept inside the span where
    /// the batcher asks. Spans of one length that follow each other run as one batch.
    fn convolve(&self, x: &Array, batch: &Batch, cache: &mut CacheView<'_>, layer: usize) -> Result<Array> {
        if self.steps == 0 {
            // a kernel of one tap looks back over nothing
            let wide = x.shape()[1];
            let state = Array::zeros(&[batch.spans().len() as i32, 1, wide], self.dtype)?;
            cache.set_state(layer, vec![state])?;
            return conv1d(&x.expand_dims(0)?, &self.conv, 1, 0, 1, wide)?.squeeze_axes(&[0]);
        }
        let [state]: [Array; 1] =
            cache.state(layer)?.try_into().map_err(|_| Error::new("an n-gram layer keeps one array of state"))?;
        let wide = x.shape()[1];
        let spans = batch.spans();
        let (mut outputs, mut states) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < spans.len() {
            let length = spans[i].len;
            let count = spans[i..].iter().take_while(|span| span.len == length).count();
            let (rows, length) = (i as i32..(i + count) as i32, length as i32);
            let start = spans[i].start as i32;
            let own = match count == spans.len() {
                true => x.reshape(&[count as i32, length, wide])?,
                false => x.range(0, start..start + count as i32 * length)?.reshape(&[count as i32, length, wide])?,
            };
            let earlier = match count == spans.len() {
                true => state.clone(),
                false => state.range(0, rows)?,
            };
            let input = concatenate(&[&earlier, &own], 1)?;
            outputs
                .push(conv1d(&input, &self.conv, 1, 0, self.dilation, wide)?.reshape(&[count as i32 * length, wide])?);
            // a copy, so the state does not keep a prompt chunk's input alive
            let last = input.range(1, length..)?;
            states.push(match length {
                1 => last,
                _ => last.contiguous()?,
            });
            for (row, span) in spans[i..i + count].iter().enumerate() {
                for &tokens in &span.keep {
                    let at = tokens as i32;
                    let kept = input.at(0, row as i32)?.range(0, at..at + self.steps)?.contiguous()?.expand_dims(0)?;
                    cache.keep_state(layer, i + row, tokens, vec![kept])?;
                }
            }
            i += count;
        }
        let join = |mut arrays: Vec<Array>| -> Result<Array> {
            match arrays.len() {
                1 => Ok(arrays.remove(0)),
                _ => concatenate(&arrays.iter().collect::<Vec<_>>(), 0),
            }
        };
        cache.set_state(layer, vec![join(states)?])?;
        join(outputs)
    }
}

impl Parameters for Ple {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.key_proj.parameters_under("key_proj", visit);
        self.value_proj.parameters_under("value_proj", visit);
        self.norm_key.parameters_under("norm_key", visit);
        self.norm_query.parameters_under("norm_query", visit);
        self.norm_conv.parameters_under("norm_conv", visit);
        self.conv.parameters_under("conv1d.weight", visit);
        visit("root", &self.root);
    }
}
