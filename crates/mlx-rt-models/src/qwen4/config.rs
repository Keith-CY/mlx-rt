//! The numbers of `config.json` the text model depends on.
use mlx_rt::{Error, Result};
use serde_json::Value;

use crate::qwen35::model::Recurrence;

/// The configuration of a Qwen4 text model: `text_config` of the checkpoint's `config.json`, or
/// its top level for a text-only checkpoint, with the defaults of the reference implementation
/// (mlx-vlm, `mlx_vlm/models/qwen4_exp/config.py`).
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: i32,
    pub layers: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    /// Which layers are gated delta layers; the others are attention over selected blocks.
    pub delta: Vec<bool>,
    /// How many streams of `hidden_size` the hyper state has
    pub streams: i32,
    /// The inner width of a hyper-connection's mix
    pub low_rank: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    /// How many features of a head the rotary encoding turns, as a share of the head
    pub rope_factor: f64,
    pub rope_base: f32,
    /// `mrope_section`: how many pairs of the rotary encoding turn by each of the three axes an
    /// image's tokens are placed on; `None` for a model that places every token by one number
    pub rope_sections: Option<[i32; 3]>,
    pub delta_key_heads: i32,
    pub delta_value_heads: i32,
    pub delta_key_dim: i32,
    pub delta_value_dim: i32,
    pub conv_kernel: i32,
    /// Whether a gated delta layer's output gate is a sigmoid (the default) or a SiLU
    pub sigmoid_gate: bool,
    pub experts: i32,
    pub experts_per_token: i32,
    /// Whether the weights of a token's experts are divided by their sum
    pub normalize_experts: bool,
    pub scorer_heads: i32,
    pub scorer_dim: i32,
    /// The most positions a query reads through its selected blocks
    pub scorer_budget: i32,
    /// The positions of a block
    pub scorer_ratio: i32,
    /// The layers with an n-gram table, counted from zero
    pub table_layers: Vec<i32>,
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub ngram_vocab_base: i64,
    pub ngram_vocab_divisor: i64,
    /// The parts the table is stored in (the layout of mlx-lm stores one per hash head instead)
    pub ngram_parts: i32,
    pub table_embed_dim: i32,
    pub table_conv_kernel: i32,
    pub seed: i64,
    /// The token no n-gram reaches across; the start of a text counts as one
    pub eos_token: u32,
    /// How the gated delta layers run their recurrence. Not in `config.json`.
    pub recurrence: Recurrence,
    /// Whether the hyper-connections run their own Metal kernels where the shape allows, or
    /// plain operations: the same values either way. Not in `config.json`.
    pub hyper_kernels: bool,
    /// Up to how many positions of a pass the model's own kernels compute the dense products
    /// of a step with what follows them: a hyper-connection's projections, their activations
    /// and its mix in two kernels ([`super::hyper_kernel::projected`]) in place of three packed
    /// products and three more operations, and the shared expert in two
    /// ([`super::experts_kernel::stacked::gate_up_single`] and
    /// [`super::experts_kernel::stacked::down_gated`], which also adds it to the picked experts'
    /// sum) in place of six. For one position the same values bit for bit; every position of several is
    /// computed as one alone is, where the plain products of several rows add in another
    /// order. Taken with [`Config::hyper_kernels`] and [`Config::experts_kernel`] where the
    /// kernels compute the matrices' packing and sizes; 0 for never. Not in `config.json`.
    pub step_kernels_upto: i32,
    /// Whether a hyper-connection whose down and inject projections are packed differently (in
    /// 5 and in 6 bits, say) takes the kernels of [`Config::step_kernels_upto`] as one whose
    /// projections are packed alike does, with what that changes in a pass of several
    /// positions; without it such a connection computes its projections by plain operations.
    /// Set by default; not in `config.json`.
    pub step_kernels_mixed: bool,
    /// Whether the picked experts' outputs are summed by a Metal kernel where the shape allows,
    /// or by plain operations: the same values either way. Not in `config.json`.
    pub experts_kernel: bool,
    /// From how many tokens of a pass on the experts' (token, expert) pairs are computed in the
    /// order of their experts, so that the pairs of one expert follow each other and its weights
    /// are read once: 3, where on an Apple M6 it begins to pay (a step of 4 tokens takes 34.7 ms
    /// for 35.7, one of 6 41.4 for 43.3; one of 2 the same either way). Not in `config.json`.
    pub experts_sorted_from: i32,
    /// Up to how many tokens of a pass the picked experts of stacks in memory are computed by
    /// two kernels that read each expert where it lies in its stack
    /// ([`super::experts_kernel::stacked`]), in place of three gathered products, an activation,
    /// and a product and a sum over the experts: the same values bit for bit, in two pieces of
    /// work for the device a layer in place of seven. Taken where the kernels compute the
    /// experts' packing and sizes; 0 for never. Stacks in trellis codes have kernels of their own
    /// for the same passes ([`super::experts_coded`]), whose values are the plain operations' to
    /// the rounding of sums added in another order. Not in `config.json`.
    pub experts_stacked_upto: i32,
    /// Whether the picked experts of a piece of a prompt, their stacks in memory, are computed
    /// by the model's kernels for pairs in the order of their experts
    /// ([`super::experts_tiles`]) where MLX would take its own
    /// ([`super::experts_tiles::follows`]): the same values bit for bit, in tiles of 8 to 32
    /// pairs, as many as an expert has, in place of 16, with the gate and up products in one
    /// kernel. Taken where the kernels compute the experts' packing and sizes. Set by default;
    /// not in `config.json`.
    pub experts_tiles: bool,
    /// From how many (token, expert) pairs for each expert of a layer the kernels of
    /// [`Config::experts_tiles`] are taken: MLX computes the pairs in tiles from 4 an expert
    /// (128 tokens for 256 experts, 8 a token) and one by one below, and there the kernels,
    /// which add a pair's products in blocks of 8 in float32 as they do for a longer piece,
    /// give other values in the last bits, as a piece read in two has. 2 by default: from
    /// there the kernels are no slower whichever experts the tokens pick. 4 or more for MLX's
    /// values in every piece. Not in `config.json`.
    pub experts_tiles_from: i32,
    /// Up to how many positions of a decoding step (a pass with no piece of a prompt in it) a
    /// layer's experts are four kernels: the router's scores, the shared expert's gate and its
    /// first two products in one; the softmax with the picks; the picked experts' first
    /// products; their down products with the shared expert's and the sum. For one position
    /// the same values bit for bit; every position of several (a step with proposed tokens) is
    /// computed as one alone is, which differs in the last bits from MLX's products of several
    /// rows. Taken where [`Config::step_kernels_upto`] and [`Config::experts_stacked_upto`]
    /// are, with the experts in memory; 0 for the kernels of those alone, 1 for steps of one
    /// position only. Not in `config.json`.
    pub step_fused_upto: i32,
    /// Every how many layers a pass without a piece of a prompt in it (a decoding step) is sent
    /// to the device while the layers after them are still being built: the same values, begun
    /// sooner. 0 for the whole step sent at once, as it is with the experts in files, which
    /// send their own reads. Not in `config.json`.
    pub step_sent_every: i32,
    /// Whether the states a step with proposed tokens may be read on from are computed apart
    /// from the step's pass, each when it is asked for, in place of one after the other inside
    /// it: the states are the same bit for bit, and a step whose tokens all hold, or none, asks
    /// for none. Set by default; not in `config.json`.
    pub states_kept_apart: bool,
    /// Whether a gated delta layer's convolution over a piece of a prompt is one kernel in place
    /// of a concatenation, MLX's convolution and the activation: the same values bit for bit, in
    /// one pass over the positions. Set by default; not in `config.json`.
    pub span_conv: bool,
    /// With the experts left in files ([`super::mapped`]): whether the experts a pass picks are
    /// put in the slots of stacks and computed as experts in memory are, picked by their slots,
    /// in place of one expert after the other. A pass in slots gives the values the experts in
    /// memory give, bit for bit. Those are not the values of one expert after the other, whose
    /// products of a piece of a prompt round differently: with this set and without it a model
    /// may pick different tokens, each as near the float32 model as the other. Under a limit
    /// the pieces shorter than [`Config::experts_slots_from`] are still computed one expert
    /// after the other, so a prompt read in pieces some of which are that short does not end
    /// in the state the experts in memory give. Not set by default; not in `config.json`.
    pub experts_slots: bool,
    /// With [`Config::experts_slots`]: whether a slot is a copy of an expert in memory of the
    /// process, in place of the file's pages where they lie. A checkpoint whose experts' arrays
    /// do not fill whole pages has copies either way. Not set by default; not in
    /// `config.json`.
    pub experts_slots_copied: bool,
    /// With [`Config::experts_slots`]: from how many tokens a pass has its experts put in
    /// slots; a pass of fewer is computed one expert after the other. 1 is every pass. Above 1
    /// the slots are for the pieces of prompts and keep nothing between passes: see
    /// [`super::mapped`]. 0, the default, chooses: every pass where the limit
    /// ([`super::ExpertFiles::limit`]) leaves every expert a slot of its own, and
    /// [`super::mapped::SLOTS_FROM`] tokens where it does not. Not in `config.json`.
    pub experts_slots_from: i32,
    /// For experts a checkpoint has in trellis codes ([`mlx_rt::trellis`]): whether their stacks
    /// are decoded whole when the model is loaded, to plain matrices in the basis of the layer's
    /// input, at the size of the matrices the codes stand for. Without it, the default, the
    /// codes stay in memory and every pass decodes the experts it picks, in the rotated basis
    /// the format computes in. The two round differently. Not in `config.json`.
    pub experts_trellis_dense: bool,
    /// With the experts left in files: what is done about the experts that are not in the
    /// system's file cache when a pass picks them ([`mlx_rt::MappedReading`]). By default
    /// they are looked up and those that lack pages are read into the cache before they are
    /// computed, the neighbours in a file together ([`mlx_rt::MappedReading::read_ahead`]):
    /// on an Apple M6 the prompt a process reads first, its experts' files not in the cache,
    /// is read 1.4 to 4 times as fast as by the page faults of the computation, and one whose
    /// experts are all there within 2 % as fast. The experts of a pass that are in use already
    /// are looked up and read with them ([`mlx_rt::MappedReading::in_use`]): under a limit
    /// near the machine's memory the system gives up the pages of experts that stay in use.
    /// `MappedReading::default()` leaves the experts
    /// to their page faults. The values computed are the same whatever is set. Not in
    /// `config.json`.
    pub experts_reading: mlx_rt::MappedReading,
    /// With [`Config::experts_slots`] under a limit: the share of the experts a pass picks,
    /// from 0 to 1, that must be in the system's file cache for the pass to take the slots; a
    /// pass with a smaller share is computed one expert after the other, as one of fewer
    /// tokens than [`Config::experts_slots_from`] is, and gives that path's values. 0, the
    /// default, leaves the choice to the number of tokens alone, and nothing is looked up:
    /// measured on an Apple M6, a pass in slots was the faster one whatever share of its
    /// experts had to be read. Not in `config.json`.
    pub experts_slots_cached: f32,
    /// With the experts left in files and read before they are computed
    /// ([`mlx_rt::MappedReading::ahead`]): whether, in a pass computed one expert after the
    /// other, the experts that are in the file cache are sent to the GPU while the others are
    /// read, in place of after them. The same products in another order of starting them: the
    /// same values bit for bit. A pass in slots is one computation over one stack, which Metal
    /// brings into memory whole, and is not divided. Not set by default; not in `config.json`.
    pub experts_overlap: bool,
    /// With the experts left in files: whether a step of one token, whose experts are read one
    /// after the other, computes the products of all of them in two calls of one kernel
    /// ([`super::experts_kernel`]) in place of three products an expert. The same values bit
    /// for bit, in fewer pieces of work for the device, which a step waits for in every layer.
    /// Taken where the kernel computes the experts' packing and sizes and every picked expert
    /// is in the file cache; the other passes are computed as without it. Set by default; not
    /// in `config.json`.
    pub experts_together: bool,
    /// With the experts left in files: how likely an expert must be picked by the next layer's
    /// pass, from 0 to 1, to be read into the system's file cache ahead of it, while this
    /// layer's are computed. A pass of many tokens picks most of a layer's experts, and all
    /// are asked for where experts picked evenly would each be picked that likely (0.9: from
    /// 73 tokens with 8 of 256 a token); a pass of few has the experts the layer picked last
    /// time asked for, which a token picks again about 0.37 of the time. The reads are done
    /// by threads that only read, behind those of the experts being taken into use, and they
    /// change no value. 0, the default, asks for none. Not in `config.json`.
    pub experts_ahead: f32,
    /// With [`Config::experts_ahead`]: the milliseconds after which experts asked for ahead
    /// that no thread has got to are dropped, to be read when they are picked. 50 by default.
    pub experts_ahead_within_ms: u32,
    /// With the experts left in files and no limit set ([`super::ExpertFiles::limit`]
    /// `u64::MAX`): the bytes of memory a limit is chosen for
    /// ([`super::ExpertFiles::limit_for`]), so that a machine the experts do not fit in half
    /// of keeps at most three quarters of its memory of them in use, and one they fit in has
    /// no limit. 0, the default, is the memory of the machine; `u64::MAX` chooses nothing and
    /// leaves the experts without a limit. Not in `config.json`.
    pub experts_memory: u64,
    /// The input embedding's rows are read from the checkpoint's files by token, and the table
    /// is not in memory ([`super::model::Input`]). The same values bit for bit. Off by default.
    /// Not in `config.json`.
    pub embedding_in_files: bool,
}

impl Config {
    /// Reads the text of a `config.json`. How the weights are quantized is not read here.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model = root.get("text_config").unwrap_or(&root);
        let int = |key: &str| -> Result<i64> {
            model[key].as_i64().ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        let or = |key: &str, default: i64| model[key].as_i64().unwrap_or(default);
        let wrong = |what: String| Error::new(format!("config.json: {what}"));
        if model["tie_word_embeddings"].as_bool().unwrap_or(false) {
            return Err(wrong("tie_word_embeddings: tied input and output embeddings are not written here".into()));
        }
        if model["hidden_act"].as_str().unwrap_or("silu") != "silu" {
            return Err(wrong(format!("hidden_act {}", model["hidden_act"])));
        }
        let sigmoid_gate = match model["output_gate_type"].as_str().unwrap_or("sigmoid") {
            "sigmoid" => true,
            "silu" => false,
            other => return Err(wrong(format!("output_gate_type {other}"))),
        };
        let rope = &model["rope_parameters"];
        match rope["rope_type"].as_str().or(rope["type"].as_str()) {
            None | Some("default") => {}
            Some(other) => return Err(wrong(format!("rotary encoding of type {other}"))),
        }
        let rope_sections = match rope["mrope_section"].as_array() {
            None => None,
            Some(sections) => {
                let sections: Vec<i32> = sections.iter().filter_map(|v| v.as_i64()).map(|v| v as i32).collect();
                if rope["mrope_interleaved"].as_bool() == Some(false) {
                    return Err(wrong("mrope_section without mrope_interleaved".to_string()));
                }
                Some(
                    <[i32; 3]>::try_from(sections)
                        .map_err(|_| wrong("mrope_section of other than three".to_string()))?,
                )
            }
        };
        let layers = int("num_hidden_layers")? as i32;
        let interval = or("full_attention_interval", 4);
        let delta: Vec<bool> = match model["layer_types"].as_array() {
            Some(types) => types
                .iter()
                .map(|kind| match kind.as_str() {
                    Some("linear_attention") => Ok(true),
                    Some("full_attention" | "indexed_attention" | "qwen_sparse_attention") => Ok(false),
                    _ => Err(wrong(format!("a layer of type {kind}"))),
                })
                .collect::<Result<_>>()?,
            None => (0..layers as i64).map(|i| (i + 1) % interval.max(1) != 0).collect(),
        };
        if delta.len() != layers as usize {
            return Err(wrong(format!("{} layer types for {layers} layers", delta.len())));
        }
        let heads = int("num_attention_heads")? as i32;
        let hidden_size = int("hidden_size")? as i32;
        let head_dim = or("head_dim", (hidden_size / heads.max(1)) as i64) as i32;
        let table_layers: Vec<i32> = match model["ple_layer_ids"].as_array() {
            None => Vec::new(),
            Some(ids) => ids
                .iter()
                .map(|id| match id.as_i64() {
                    // the config counts layers from one
                    Some(id) if id >= 1 && id <= layers as i64 => Ok(id as i32 - 1),
                    _ => Err(wrong(format!("ple_layer_ids has {id}, which is not a layer"))),
                })
                .collect::<Result<_>>()?,
        };
        let eos_token = match (&model["eos_token_id"], table_layers.is_empty()) {
            (Value::Number(one), _) => one.as_u64(),
            (Value::Array(many), _) => many.first().and_then(Value::as_u64),
            (_, true) => Some(0),
            _ => None,
        };
        let eos_token = eos_token
            .ok_or_else(|| wrong("a model with an n-gram table needs text_config.eos_token_id".into()))?
            as u32;
        if or("indexer_kv_heads", 1) != 1 {
            return Err(wrong("indexer_kv_heads other than 1".into()));
        }
        let config = Config {
            hidden_size,
            layers,
            vocab_size: int("vocab_size")? as i32,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            delta,
            streams: int("hc_count")? as i32,
            low_rank: int("hc_lowrank")? as i32,
            heads,
            kv_heads: int("num_key_value_heads")? as i32,
            head_dim,
            rope_factor: rope["partial_rotary_factor"]
                .as_f64()
                .or(model["partial_rotary_factor"].as_f64())
                .unwrap_or(0.25),
            rope_base: rope["rope_theta"].as_f64().unwrap_or(10_000_000.0) as f32,
            rope_sections,
            delta_key_heads: int("linear_num_key_heads")? as i32,
            delta_value_heads: int("linear_num_value_heads")? as i32,
            delta_key_dim: int("linear_key_head_dim")? as i32,
            delta_value_dim: int("linear_value_head_dim")? as i32,
            conv_kernel: int("linear_conv_kernel_dim")? as i32,
            sigmoid_gate,
            experts: int("num_experts")? as i32,
            experts_per_token: int("num_experts_per_tok")? as i32,
            normalize_experts: model["norm_topk_prob"].as_bool().unwrap_or(true),
            scorer_heads: int("indexer_n_heads")? as i32,
            scorer_dim: int("indexer_head_dim")? as i32,
            scorer_budget: int("indexer_budget")? as i32,
            scorer_ratio: int("indexer_compress_ratio")? as i32,
            table_layers,
            ngram_size: or("ngram_size", 3) as i32,
            heads_per_ngram: or("heads_per_ngram", 8) as i32,
            ngram_vocab_base: or("ngram_vocab_size_base", 20_000_000),
            ngram_vocab_divisor: or("make_ngram_vocab_size_divisible_by", 512),
            ngram_parts: or("split_ngram_parts", 512) as i32,
            table_embed_dim: or("ple_embed_dim", hidden_size as i64) as i32,
            table_conv_kernel: or("ple_conv_kernel_size", 4) as i32,
            seed: or("seed", 1234),
            eos_token,
            recurrence: Recurrence::default(),
            hyper_kernels: true,
            step_kernels_upto: 8,
            step_kernels_mixed: true,
            experts_kernel: true,
            experts_sorted_from: 3,
            experts_stacked_upto: 8,
            experts_tiles: true,
            experts_tiles_from: 2,
            step_fused_upto: 8,
            step_sent_every: 1,
            states_kept_apart: true,
            span_conv: true,
            experts_slots: false,
            experts_slots_copied: false,
            experts_slots_from: 0,
            experts_trellis_dense: false,
            experts_reading: mlx_rt::MappedReading::read_ahead(),
            experts_slots_cached: 0.0,
            experts_overlap: false,
            experts_together: true,
            experts_ahead: 0.0,
            experts_ahead_within_ms: 50,
            experts_memory: 0,
            embedding_in_files: false,
        };
        config.check().map_err(wrong)?;
        Ok(config)
    }

    fn check(&self) -> std::result::Result<(), String> {
        let c = self;
        if c.hidden_size < 1 || c.layers < 1 || c.vocab_size < 1 || c.heads < 1 || c.kv_heads < 1 || c.head_dim < 2 {
            return Err("sizes that are not positive".into());
        }
        if c.heads % c.kv_heads != 0 {
            return Err("attention heads that are not a multiple of the key and value heads".into());
        }
        if c.streams < 1 || c.low_rank < 1 || c.experts_per_token < 1 || c.experts < c.experts_per_token {
            return Err("hc_count, hc_lowrank or the numbers of experts are not usable".into());
        }
        if c.scorer_heads < 1 || c.scorer_ratio < 1 || c.scorer_budget < c.scorer_ratio || c.scorer_dim < 2 {
            return Err("indexer_* are not usable".into());
        }
        if c.scorer_budget % c.scorer_ratio != 0 {
            return Err("indexer_budget is not a multiple of indexer_compress_ratio".into());
        }
        if c.rope_dims() > c.scorer_dim || c.rope_dims() > c.head_dim {
            return Err("more rotary features than a head has".into());
        }
        if let Some(&layer) = c.table_layers.iter().find(|&&layer| !c.delta[layer as usize]) {
            return Err(format!("ple_layer_ids names layer {}, which is not a gated delta layer", layer + 1));
        }
        let heads = c.table_heads();
        if c.ngram_size < 2
            || c.heads_per_ngram < 1
            || c.table_embed_dim % heads != 0
            || c.ngram_parts < 1
            || c.ngram_vocab_divisor < 1
            || c.ngram_vocab_base < 2
            || c.table_conv_kernel < 1
        {
            return Err("the n-gram table's numbers are not usable".into());
        }
        Ok(())
    }

    /// The width of the hyper state: every stream side by side.
    pub fn wide(&self) -> i32 {
        self.streams * self.hidden_size
    }

    /// The features of a head the rotary encoding turns: the same number in an attention head and
    /// in a scorer head.
    pub fn rope_dims(&self) -> i32 {
        (self.head_dim as f64 * self.rope_factor) as i32
    }

    /// The most blocks a query reads.
    pub fn top_blocks(&self) -> i32 {
        self.scorer_budget / self.scorer_ratio
    }

    /// The longest sequence in which every query reads every position before it: with more
    /// positions, some query has more complete blocks before it than it may read.
    pub fn dense_positions(&self) -> i32 {
        self.scorer_budget + self.scorer_ratio - 1
    }

    /// The hash heads of an n-gram table: `heads_per_ngram` for each n-gram longer than one token.
    pub fn table_heads(&self) -> i32 {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// The tokens before a position that its n-grams read.
    pub fn context(&self) -> usize {
        match self.table_layers.is_empty() {
            true => 0,
            false => self.ngram_size as usize - 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Config;

    /// The head of this family is not read off the embedding table: the refusal names the field.
    #[test]
    fn tied_embeddings_are_refused_by_the_name_of_the_field() {
        for text in [r#"{"tie_word_embeddings": true}"#, r#"{"text_config": {"tie_word_embeddings": true}}"#] {
            let error = Config::from_json(text).err().unwrap();
            assert!(error.message().contains("tie_word_embeddings"), "{}", error.message());
        }
    }
}
