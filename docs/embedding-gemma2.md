# EmbeddingGemma 2 in mlx-rt-models: design and measurements

The encoder of texts, images and sounds of `google/embeddinggemma-2` (`model_type`
`embedding_gemma2`) in `mlx-rt-models`, feature `embedding_gemma2`: what is computed, how it is
called, what was measured against the reference, and what is left. The measurements are from an
Apple M3 Ultra 256 GB with the library built from source for macOS 26.2, on the GPU, with the
checkpoint as published (bfloat16, 0.82 GiB of text and vision weights).

What is computed follows mlx-vlm 0.8.3 (`mlx_vlm/models/embedding_gemma2`, and for sounds
`mlx_vlm/models/gemma4/audio.py` and `audio_feature_extractor.py`), run with mlx 0.33.0, the
release of the MLX this library vendors. `crates/mlx-rt-models/tools/embedding_gemma2` has the
scripts that wrote what the tests compare against. Sounds are section 8.

## 1. The model

| | |
|---|---|
| Text stack | 24 layers of width 512, MLP of 2,048, vocabulary of 262,144 |
| Attention | every position sees the others (an encoder). Layers 6, 12, 18 and 24 see the whole row: 4 heads of 512 over 1 key head, rotary base 1,000,000. The others see the 512 positions before and the 512 after: 4 heads of 256 over 2 key heads, base 10,000 |
| Per-layer input | the embeddings the first layer reads, times `512^-0.5`, through one projection to 24 parts of 512, each normalized; a layer adds its part to its stream after the MLP, through a gated block |
| Tail | final norm, projection to 768, the mean over the positions that are not padding, division by the vector's length |
| Image | Gemma 4's vision tower (16 layers of width 768) and its projection; the image's soft tokens stand in the row `first, begin-image, soft tokens, end-image, last` |
| Sound | the checkpoint's audio tower (12 conformer blocks of width 1,024 over log-mel features) and its projection; the sound's soft tokens, one for every 40 ms, stand in the row `first, begin-audio, soft tokens, end-audio, last`. Built only when asked for (section 8) |

The head sizes of a layer come from the configuration's `per_layer_config`, the per-layer width
from `hidden_size_per_layer_input`. The last layer sees the whole row whatever its type says, as
in the reference.

## 2. Calling it

```rust
let model = worker.own(|| embedding_gemma2::Model::open("model-directory"))?;
// [rows, 768], float32, each row of length one
let vectors = cx.with(&model, |model| model.embed_tokens(&[&first[..], &second[..]]))?;
```

- `Model::embed_tokens(&[&[u32]])`: rows of token ids as the checkpoint's tokenizer writes them
  (first token 2, last token 1; a row cut short keeps both). Rows of different lengths are padded
  on the right and the padding is masked: no token sees it and it is not in the mean.
- `Model::embed_image(&Prepared)`: one image prepared by `gemma4::image::prepare` with
  `Model::image_options(budget)`, the budget one of 70, 140, 280, 560, 1,120 soft tokens.
  `Model::embed_with_images` takes a row that has text around images. `Model::embed_images`
  takes several images, of any sizes: each goes through the tower on its own, and their rows
  through the encoder as one padded batch, so a row of its result is the image alone as a row
  of a batch of texts is the text alone (below, "A batch").
- `Model::embed_audio(&Features)`, `Model::embed_with_audio` and `Model::embed_sounds`: the same
  three for sounds, on a model opened with its audio tower (section 8).
- `Model::layer_outputs` gives the embeddings and every layer's output for one row, for
  comparing with a reference.

The model is not a `BatchModel`: it keeps nothing between calls and has no scores to sample. It
is built on the worker that holds its arrays and called in a step of a task there, so a long
batch is one step among the worker's other tasks. The registry knows the `model_type` and
answers with an error that names `Model::open`, rather than with "unknown model type".

Tokenizing is the caller's, as for the other models.

## 3. Element types

| Step | Type |
|---|---|
| Embeddings, layers, per-layer inputs, final norm, projection | the weights' (bfloat16 as published) |
| Rotary encoding | frequencies and angles (positions times frequencies) in float32; cosines and sines rounded to the weights' type |
| Mean over positions, length of the vector, the vectors | float32 |
| Vision tower | as in Gemma 4: the weights' type |
| Audio tower | float32, with the weights' values; its embeddings are rounded to the weights' type where they enter the row (section 8) |

## 4. What had to be found out

**Which reference.** mlx-vlm 0.8.3 with mlx 0.33.0 (with mlx 0.32.5 the comparisons of section 5
came out the same in every digit; the small model's results differ in their last bits). transformers 5.27.1's own
`EmbeddingGemma2Model` (torch 2.16.0, float32, CPU) gives the same vectors as mlx-vlm in float32:
within 2.5e-7 with a cosine of 1.0 on the eight texts and five images of the reference set.

**The vision tower.** `gemma4::Vision::encode` gives the reference's embeddings as it is, with
one image, not padded. The reference's processor pads an image to its budget and its tower masks
the padding; in the reference itself, the padded image against the image alone, and two images
of different sizes in one padded batch against each alone, differ by 1.9e-6 at most in float32,
and in bfloat16 by one step of rounding (0.0156 at most, 2e-5 to 3e-5 on average of elements of
0.98). Padding changes nothing but rounding, so an image is run alone.

**Rotary frequencies.** They do not have to be the reference's bits, and cannot be computed to
be. The reference computes `1 / base^(2i / dims)` in float32 with MLX on the GPU, whose power
differs from the same expression on the CPU at 32 of 128 frequencies (and at 78 of 256 for the
wide heads) and from the value rounded from float64 at 61 and 122; no host formula tried gives
the GPU's bits. Here each frequency is the float32 nearest to its value, the same on every device.
What that costs:

| | float32 weights | bfloat16 weights |
|---|---|---|
| The reference with every frequency one step of float32 up, against itself | 3.1e-7 at most | 13 tokens: identical. 215 to 1,024 tokens: 0.0019 at most, cosine 0.99988 at least |
| This implementation against the reference | 2.1e-7 at most | 11 to 28 tokens: identical. 215 to 1,024 tokens: 0.0019 at most, cosine 0.99987 at least |
| This implementation given the reference's frequencies (a one-off run, with MLX 0.32.5) | | every text and the batch identical, bit for bit |

A short text's angles are small enough that the cosines and sines round to the same bfloat16;
a long text's do not, and the difference then grows through 24 layers of bfloat16 to what the
reference's own bfloat16 vectors are from its float32 ones (0.0020, cosine 0.99990).

**A batch.** In float32 a row's vector in a padded batch is the row's alone to 2.5e-7. In
bfloat16 it is 0.0021 away (cosine 0.99985), in the reference by the same amount: the attention
over a padded row rounds differently. A position of padding in a row far shorter than the
longest has nothing within the window to look at; here it looks at the whole of its row, which
changes no vector, since nothing reads it.

**Resizing.** Pillow resamples the columns before the rows when an image's height shrinks by
more than twice what its width does, and rounds to bytes between the passes. The shared resize
(`mlx_rt_models::image::resize`, used by Gemma 4 and Qwen4 too) always did the rows first, which
gave bytes up to 5 steps from Pillow's for such images (a 300 by 900 image at 70 soft tokens: 6%
of the bytes). It now follows Pillow's order, and every image of the reference set resizes to
the processor's bytes.

## 5. Against the reference

Largest difference of an element and smallest cosine, over vectors of length one (an element is
0.036 at the root of its mean square). `tests/embedding_gemma2/real.rs` holds these to the bars
in its comments.

| | float32 weights | as published (bfloat16) |
|---|---|---|
| 8 texts alone: 11 to 28 tokens in several scripts, 215, 754, 1,024 (cut by the tokenizer) | 2.1e-7, 1.0 | 0.0019, 0.99987 (the five short ones identical) |
| 7 of them in one padded batch | 3.2e-7, 1.0 | 0.0020, 0.99990 |
| 25 layer outputs of the 754-token text | mean 6.4e-6 at most; largest 0.0029 where elements reach 65 | mean 0.043 at most of a mean size 0.86; largest 11.1 where elements reach 53 |
| PNG files (640 by 480, 1,024 square, 96 by 64) at budgets 70 to 1,120 | 1.2e-7, 1.0 | 0.0015, 0.99996 |
| The tower's embeddings for those | 6.5e-5 at most, 2e-6 on average | 0.375 at most, 0.013 to 0.018 on average, of elements of 0.98 |
| Every image from the pixels Pillow decoded | 1.4e-7, 1.0 | 0.0015, 0.99995 |
| JPEG files (300 by 900, 1,600 by 400) from the file | 0.0041, 0.99946 | 0.0035, 0.99957 |
| Text around an image | 1.1e-7, 1.0 | 0.0014, 0.99994 |

The reference's own bfloat16 vectors against its float32 ones, for scale: texts 0.0020, 0.99990;
images 0.0017, 0.99992; its layer outputs up to 6.4 apart at the end.

The JPEG rows are the decoder's: this crate's JPEG decoder rounds differently from Pillow's
(up to 5 steps in a byte of these files, which are synthetic noise and gradients, 0.2 on
average), and the vector follows. From the same pixels the vectors agree as for PNG files.

`tests/embedding_gemma2/tiny.rs` runs in CI without a checkpoint: a model of six small layers
with every feature of the real one (both kinds of layer, per-layer head sizes, per-layer inputs,
a small vision tower), written and run on the CPU by the reference, in float32 and bfloat16.

## 6. Speed and memory

As published, best of five calls after two. Memory is MLX's peak during the calls over the
0.82 GiB of weights.

| Tokens in a row | Rows | Texts a second | A call | Peak over the weights |
|---|---|---|---|---|
| 16 | 1 | 124 | 8.0 ms | 0.01 GiB |
| 16 | 8 | 745 | 10.7 ms | 0.08 GiB |
| 16 | 32 | 1,533 | 20.9 ms | 0.28 GiB |
| 128 | 1 | 93 | 10.8 ms | 0.08 GiB |
| 128 | 8 | 238 | 33.6 ms | 0.51 GiB |
| 128 | 32 | 300 | 107 ms | 0.98 GiB |
| 512 | 1 | 41 | 24.5 ms | 0.36 GiB |
| 512 | 8 | 66 | 122 ms | 0.88 GiB |
| 512 | 32 | 73 | 439 ms | 1.13 GiB |
| 2,048 | 1 | 10.1 | 98.9 ms | 0.70 GiB |
| 2,048 | 8 | 11.6 | 687 ms | 1.47 GiB |
| 2,048 | 32 | 11.8 | 2.71 s | 5.69 GiB |

| Image | A call (tower and encoder) | Peak over the weights |
|---|---|---|
| 63 soft tokens (budget 70) | 31 ms | 0.45 GiB |
| 266 soft tokens (budget 280) | 97 ms | 0.79 GiB |
| 1,064 soft tokens (budget 1,120) | 534 ms | 0.83 GiB |

mlx-vlm on the same machine, the same rows: 116 texts a second at 16 tokens alone and 1,467 in
rows of 32; 87 and 298 at 128 tokens; 39 and 73 at 512; 10.0 and 11.8 at 2,048.

## 7. Not done

- Video frames.
- Several images, or several sounds, in one call of a tower: each is a call of its tower
  (`embed_images` and `embed_sounds` batch the encoder after it).
- Reading sound files and resampling: the caller gives 16 kHz samples of one channel.
- Quantized conversions and checkpoints whose names carry a `model.` prefix: only the published
  checkpoint's names and bfloat16 or float32 weights were run.
- Tokenizing and the prompts the model card prefixes to queries and documents: the caller's.

## 8. Sounds

```rust
use mlx_rt_models::embedding_gemma2::features::Extractor;
use mlx_rt_models::embedding_gemma2::{Model, Towers};

let model = worker.own(|| Model::open_with("model-directory", Towers::ALL))?;
// on any thread: 16 kHz, one channel, samples in -1 to 1
let extractor = Extractor::new(&worker.run_with(&model, |model| model.feature_options())?)?;
let features = extractor.log_mel(&samples)?;
// [768], float32, of length one
let vector = cx.with(&model, |model| model.embed_audio(&features))?;
```

**What is built.** `Model::open` is as it was: the vision tower, and the audio tower's weights
left in the files. `Model::open_with(path, Towers { vision, audio })` chooses; a tower that is
not built costs no memory. The text encoder with the audio tower alone is 1.15 GB of MLX's
memory as published.

**Features** (`embedding_gemma2::features`, on the host). Frames of 320 samples every 160, the
first centred on the sound's first sample, under a periodic Hann window; the sizes of the 257
frequencies of a transform of 512; 128 triangular filters on the HTK mel scale from 0 to
8,000 Hz; the natural logarithm of each filter's sum plus 0.001. A sound of `n` samples has
`(n - 161) / 160 + 1` frames (rounded down) and a quarter of that, rounded up twice, soft
tokens: 25 a second. What is past 480,000 samples (30 seconds) is not read, as in the
reference's extractor; `Extractor::soft_tokens(samples)` says how many placeholders a row
needs. The reference pads a sound to a multiple of 128 samples and masks the frames that reach
into the padding; a frame that is valid reads none of it, so only those are computed here.

**The tower** (`embedding_gemma2::audio`). Two 3 by 3 convolutions of stride 2, each with a norm
over its channels and a ReLU, leave a quarter of the frames; a projection takes them to width
1,024. Each of the 12 blocks: a feed-forward part, attention, a convolution of each feature over
the row and the 4 before it, a second feed-forward part, a norm. The attention looks back only:
the rows are cut into chunks of 12, and a row attends to itself and the 11 rows before it,
by the products of queries and keys plus the products of the queries and a projection of the
sinusoidal encoding of each distance, squashed by `tanh` to 50. Every linear layer holds its
input and output within bounds the checkpoint stores. A projection to 1,536, a norm without
weights and a projection to 512 give the rows that take the placeholders' places.

One sound is run at a time, every frame valid. In the reference itself, two sounds of different
lengths in one padded batch against each alone differ by 2.9e-5 at most (cosine 0.9999998 at
least) as published and 1.3e-5 in float32: padding changes nothing but rounding.

**Element types.** The features are float32, and with float32 features MLX computes the whole
tower in float32, whatever type the weights are stored in. Two things are computed in the
weights' type, in the reference and here: the projection of the distances' encoding, and the
scale of each feature of the queries. They matter: the reference's embeddings from the weights
as published are up to 0.60 from those from the weights cast to float32 (elements of 1.08 on
average; a row's cosine 0.9939 at least) for a sound of 30 seconds, and the vectors 0.0025
(cosine 0.99975 at least).

**Against the reference.** Six made-up sounds (tones that glide, pulses, noise) of 0.25, 1, 3.3
(not a multiple of 128 samples), 11, 30 and 34 seconds (cut to 30), which are 6 to 750 soft
tokens, and a row with text around two of them; one run of each, by
`tests/embedding_gemma2/real_audio.rs`, which holds them to the bars in its comments.

| | float32 weights | as published (bfloat16) |
|---|---|---|
| Features made here against the reference's extractor (logarithms, from -6.9 to about 4) | 6.2e-5 at most | the same features |
| The tower's embeddings, from the reference's features | identical, bit for bit | identical, bit for bit |
| Vectors, from the reference's features: largest difference, smallest cosine | 3.0e-7, 1.0 | 0.0027, 0.99993 (the 0.25 s sound identical) |
| Vectors, from the samples | 4.5e-7, 1.0 | 0.0041, 0.99991 |
| Text around two sounds | 9.7e-8, 1.0 | 0.00076, 0.99998 |

The features differ in their last bits because the transform here is computed in double
precision and rounded, where the reference's is single precision. As published the vectors are
apart by what the text encoder's bfloat16 rounding makes of a difference in its input (section
4, the rotary frequencies), which is the size of the reference's own bfloat16 vectors from its
float32 ones.

`tests/embedding_gemma2/tiny_audio.rs` runs in CI without a checkpoint: a text encoder of three
layers and a tower of two blocks whose bounds cut, written and run on the CPU by the reference
(`tools/embedding_gemma2/tiny_audio_reference.py`), in float32 and bfloat16, for four sounds of
400 to 16,128 samples. Measured against it on the GPU: features within 5.2e-6; the tower's
embeddings within 2.6e-6 of their mean size; vectors within 5.7e-7 in float32 and 0.00081
(cosine 0.9999986) in bfloat16.

**Speed.** As published, the best of three calls after one; the features are one host thread.

| Sound | Soft tokens | Features | A call (tower and encoder) |
|---|---|---|---|
| 0.25 s | 6 | 0.2 ms | 16 ms |
| 1 s | 25 | 1.0 ms | 21 ms |
| 3.3 s | 83 | 3.4 ms | 29 ms |
| 11 s | 275 | 11 ms | 44 ms |
| 30 s | 750 | 33 ms | 86 ms |

**Not the reference's.** The checkpoint's `processor_config.json` names an `audio_seq_length` of
280 soft tokens (11.2 seconds); the reference's processor does not cut a sound there, and
neither does this: a sound gives as many soft tokens as its frames do, up to the 750 of 30
seconds. A caller that wants a shorter limit cuts the samples.
