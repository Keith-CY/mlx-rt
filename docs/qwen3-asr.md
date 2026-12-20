# Qwen3-ASR in mlx-rt-models: design and measurements

Speech to text with Qwen3-ASR (`model_type` `qwen3_asr`) in `mlx-rt-models`, feature
`qwen3_asr`, with its prompt in `mlx-rt-chat`: what is computed, how it is called, what was
measured against the reference, and what is left. The measurements are from an Apple M3 Ultra
256 GB with the library built from source for macOS 26.2, on the GPU, with
`mlx-community/Qwen3-ASR-1.7B-8bit` (the decoder's weights in 8 bits, the audio tower's in
bfloat16; 2.3 GiB).

What is computed follows mlx-audio 0.6.12 (`mlx_audio/stt/models/qwen3_asr/qwen3_asr.py`), run
with mlx 0.33.0, the release of the MLX this library vendors, and transformers 5.27.1, whose
`WhisperFeatureExtractor` mlx-audio makes the features with (on its NumPy path: no torch
installed). `crates/mlx-rt-models/tools/qwen3_asr` has the two scripts that wrote what the tests
compare against.

## 1. The model

| | |
|---|---|
| Features | 16 kHz samples to 128 log-mel bins, a frame every 160 samples: Whisper's (reflected padding of 200 samples, Hann window of 400, Slaney's mel filters to 8 kHz, `log10`, nothing lower than 8 below the highest, `(x + 4) / 4`) |
| Audio tower | the frames in chunks of 100; for each chunk three 3 by 3 convolutions of stride 2 to 480 channels with GELU, the 16 remaining bins of every channel through one projection to 1,024, sinusoidal positions that start over in every chunk; 24 layers (norm before, 16 heads, MLP of 4,096) whose attention stays within windows of 104 rows (800 frames); a final norm and two projections to the decoder's width, 2,048 |
| Rows | 13 for every 100 frames, and for a remainder what three halvings (rounding up) leave: 10 seconds are 130 rows, 30 seconds 390 |
| Decoder | Qwen3: 28 layers of width 2,048, 16 heads of 128 over 8 key heads with the queries and keys normalized, rotary base 1,000,000, MLP of 6,144, vocabulary of 151,936, the scores from the embedding table |
| Prompt | `<\|im_start\|>system\n{context}<\|im_end\|>\n<\|im_start\|>user\n<\|audio_start\|>`, a `<\|audio_pad\|>` for every row, `<\|audio_end\|><\|im_end\|>\n<\|im_start\|>assistant\n`; with the language given, `language {name}<asr_text>` after it |
| Answer | `language {name}<asr_text>{text}`, or the text alone when the prompt gave the language; `language None<asr_text>` for a sound without speech |

The numbers are the 1.7B checkpoint's; all of them are read from its `config.json`
(`thinker_config.audio_config`, `thinker_config.text_config`) and `preprocessor_config.json`.

## 2. Calling it

```rust
let (decoder, encoder, extractor, audio) = worker
    .spawn_task(Priority::Normal, |cx| {
        let speech = qwen3_asr::open("model-directory")?;
        let (extractor, audio) = (speech.extractor()?, speech.encoder.config.clone());
        Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, audio)))
    })
    .wait()?;
let batcher = Batcher::spawn(&worker, decoder, BatcherOptions::default())?;

let features = extractor.log_mel_pcm16(&samples)?;            // any thread
let rows = /* in a step on the worker */ encoder.encode(&features)?;
let prompt = mlx_rt_chat::qwen3_asr::prompt(&text, audio.placeholders(features.frames), &options)?;
let mut request = Request::new(prompt.tokens, 512);
request.media = vec![Media { hash, start: prompt.audio_start as u32, len: prompt.placeholders as u32,
                             embeddings: rows, bidirectional: false, places: None }];
```

`examples/qwen3_asr` is the whole of it for WAV files.

- `qwen3_asr::Extractor` (`features.rs`): `log_mel(&[f32])` and `log_mel_pcm16(&[i16])`, 16 kHz,
  one channel. Nothing of MLX is in it: it runs on the thread that has the samples.
  `features::cut` says where to cut a long sound.
- `qwen3_asr::Encoder::encode(&Features)` (`audio.rs`): the rows of one sound,
  `[placeholders, 2048]`, float32. Called in a step on the worker that holds the checkpoint.
  `AudioConfig::placeholders(frames)` is their number, known before the tower runs.
- `qwen3_asr::Served` (`served.rs`): the decoder as a `BatchModel`. A request is the prompt's
  ids with the rows as its `Media`, as an image's rows are for the vision models: the batcher's
  cache of prompts, its stop sequences, sampling and scheduling among other requests apply
  unchanged, and tokens come out one by one.
- `qwen3_asr::open` and `from_checkpoint` give both halves (`Speech`). `Registry::builtin()` has
  the `model_type`; `Loaded` has no place for an audio tower, so the registry's loader gives the
  decoder alone and leaves the tower's weights unread. A program that wants to hear calls `open`.
- `mlx_rt_chat::qwen3_asr`: `prompt` (the ids and where the placeholders are), `prompt_text`,
  `split_answer` (the language and the text of an answer), `language_name` (`en`, `zh-CN`,
  `english` to the names the model uses), `join_pieces` (the texts of a cut sound as one).

## 3. Element types

| Step | Type |
|---|---|
| Features | computed in float64, given as float32 |
| Audio tower | float32: its weights are bfloat16 in the published conversions and its input float32, and the reference lets the two promote. The tower's rows are float32 |
| Positions of the tower | computed in float32 with MLX on the device, as the reference does |
| Decoder | the type of its weights (bfloat16 as published); the rows are cast to it where they replace the placeholders |
| Rotary encoding | MLX's (`fast::rope_dynamic`), as the reference's `nn.RoPE` |

## 4. What had to be found out

**Which reference.** mlx-audio 0.6.12 runs on mlx 0.33.0 as installed, with transformers 5.27.1
for the features and the tokenizer.

**The features: on the host, in float64.** `WhisperFeatureExtractor` without torch computes the
spectrum with NumPy in float64, keeps it as complex64, and takes its squared size, the filters
and the logarithm in float64 again. Doing the same on the host gives its float32 values
exactly: every value of every sound of section 5 is the reference's. With `mlx_rt::fft` the transform would be float32 on the device;
measured with the same steps in float32 on the reference's side, the features are then
up to 1.5e-4 from the reference's (4e-7 on average) and the tower's rows up to 3.8e-6 (3e-8 on
average): no transcript would change, but nothing would be the reference's bits either. On
the host a second of sound takes 0.8 ms on one thread (1,250 to 1,300 times real time), a
tenth to a half of what the tower then takes, and it can run off the worker while the device
does something else. So the host path is the only one.

**A long sound.** The tower takes any length: chunks of 100 frames, attention in windows of 800
frames, so its cost grows with the length and not with its square. What limits a request is the
decoder: 13 rows of prompt for every second. The reference cuts at 1,200 seconds (15,600 rows),
at the quietest tenth of a second within 5 seconds of the limit, runs the pieces one after the
other, pads a piece shorter than a second to a second, and joins the texts. Here the cut is a
function of the library (`features::cut`, the same places: section 5), and running the pieces
and joining them is the caller's (`mlx_rt_chat::qwen3_asr::join_pieces` joins as the reference
does; `examples/qwen3_asr` does all of it), since each piece is a request of its own to the
batcher and the pieces can run side by side there.

**Several chunks in one call against chunk by chunk.** Not the same rows, in the reference
either. A chunk's convolutions see only the chunk, but the reference pads the last, shorter
chunk with zeros to the length of the others before the convolutions, whose biases then put
something where the padding was, and the last row of the sound reads it. The same tail alone, as
a sound of its own, is not padded. The layers' attention then mixes all rows of a window, across
chunks. So a sound's rows are those of the whole sound in one call, as the reference computes
them, and a streaming caller that encodes what has arrived again gets other rows for the
earlier part only within the last window of 8 seconds.

**Attention in windows.** The reference builds a mask of rows by rows with the windows as blocks.
Here the whole windows are a batch `[windows, 104, width]` and the remainder a second, smaller
one, without a mask: the same sums, and memory that does not grow with the square of the length.

**The convolutions' chunks.** `conv_chunksize` (500) is in the configuration and unused by the
reference, which convolves all chunks of a sound at once. Here they go 500 at a time, which
bounds the memory of a long sound and changes no number.

**WAV files.** Not in the library: samples in. `examples/qwen3_asr` reads 16 kHz, one channel,
16-bit WAV in thirty lines, and neither it nor the library resamples.

**Partial text.** The batcher gives tokens as they are picked, and `mlx_rt_chat::Detokenizer`
turns them into text; nothing more is needed for the text of a sound that has ended. Hearing
a sound while it is still arriving (the reference's `stream_transcribe`, which transcribes
growing prefixes and keeps what stays the same) is not written.

## 5. Against the reference

The sounds are synthetic: the system's voices reading English (2.5, 4.8, 10, 30 and 67.37
seconds) and Chinese (13.4 seconds), and a second of tones and noise.
`tests/qwen3_asr/real.rs` holds these to the bars in its comments; `examples/qwen3_asr --check`
is the transcripts' check.

| | Measured | Bar of the test |
|---|---|---|
| Features of the 7 sounds (100 to 6,737 frames of 128 bins) | every value the same | 2e-6 |
| The tower's rows: 13, 33 and 63 rows (one pass) | every value the same | 2e-5, and 2e-7 on average |
| 130, 175 and 390 rows (whole windows and a remainder) | within 2.9e-7, 3.6e-7, 4.8e-7; 1.6e-8 on average at most | the same |
| 876 rows (67.37 s: 68 chunks with a short last one, 8 windows and a remainder) | within 1.8e-6, 2.1e-8 on average, of elements of 0.017 | the same |
| The decoder's scores after the prompts of 2.5 s and 10 s (48 and 145 tokens) and after each of 8 greedy tokens | within 0.78 at the worst of 151,936 scores, 0.17 on average at most; the 9 greedy tokens the same | 1.0, and 0.2 on average |
| The reference against itself, the same prompts read in two calls | 0.69 and 0.81, 0.13 and 0.15 on average | |
| Transcripts at temperature 0, 11 cases: English and Chinese, with and without a context, with and without the language given, and the tones | the prompt's ids (28 to 891), the generated ids (3 to 271), the text, and the language and text apart: all the reference's | equal |
| Where a sound is cut: 67.37 s into pieces of 20 s and of 7 s at most, 13.44 s into 4 s, 30 s into 29.5 s | the 19 ends of the pieces are the reference's | equal |

The decoder computes in bfloat16 with 8-bit weights on both sides, where the scores of the
likely tokens are 35 to 47 and neighbouring numbers 0.25 apart: this implementation is as far
from the reference as the reference is from itself when it reads a prompt in another shape. The
small model in float32 (below) is what holds the decoder to the reference's arithmetic.

With a context of the names in the 4.8-second sentence the model writes them as given
(`Kowalczyk`, `Oyelaran`, `Xenakis`, `Reykjavik`); without, as it hears them. Both are the
reference's tokens.

`tests/qwen3_asr/tiny.rs` runs in CI without a checkpoint: a tower of two layers over 16 mel
bins and a decoder of two layers, written and run on the CPU by the reference in float32 and as
the published conversions are (bfloat16, the decoder in 8 bits). Features of 2.37 and 0.5
seconds: every value the reference's, with 16 and with 128 bins. The tower's rows (three chunks
with a short last one, a window and part of one; and one short chunk): within 3.6e-7. The
decoder's scores after a prompt with the 31 rows and after each of 4 greedy tokens: within
4.3e-6 in float32, also with the prompt read in pieces of 9 tokens, and within 0.11 in bfloat16
with 8-bit weights (the bar is 0.25).

## 6. Speed and memory

One request at a time, greedy, as `examples/qwen3_asr --check` prints it: the best of 4 runs
of each part, every run a sound the batcher's cache of prompts has not seen. The reference is
mlx-audio on the same machine, the best of 3 runs after a first (`tools/qwen3_asr/reference.py`);
its decoder's time is its whole time less its features and tower, which it timed in calls of
their own.

| Sound | Rows | | Features | Tower | Decoder | First token, from the samples | All | Sound a second of work |
|---|---|---|---|---|---|---|---|---|
| 1 s (tones) | 13 | here | 0.8 ms | 18.8 ms | 32 ms | 34 ms | 52 ms | 19.2 s |
| | | mlx-audio | 1.0 ms | 19.1 ms | 33 ms | 41 ms | 53 ms | 18.8 s |
| 2.5 s | 33 | here | 1.9 ms | 19.0 ms | 80 ms | 38 ms | 101 ms | 24.8 s |
| | | mlx-audio | 1.8 ms | 20.4 ms | 80 ms | 47 ms | 102 ms | 24.6 s |
| 10 s | 130 | here | 7.6 ms | 31.6 ms | 241 ms | 86 ms | 280 ms | 35.7 s |
| | | mlx-audio | 6.6 ms | 26.9 ms | 223 ms | 82 ms | 256 ms | 39.1 s |
| 13.4 s (Chinese) | 175 | here | 10.4 ms | 35.6 ms | 233 ms | 92 ms | 279 ms | 48.2 s |
| | | mlx-audio | 8.4 ms | 28.7 ms | 217 ms | 90 ms | 254 ms | 52.9 s |
| 30 s | 390 | here | 24.0 ms | 50.5 ms | 723 ms | 181 ms | 798 ms | 37.6 s |
| | | mlx-audio | 20.3 ms | 45.8 ms | 640 ms | 157 ms | 706 ms | 42.5 s |
| 67.37 s | 876 | here | 53.6 ms | 97.5 ms | 1,530 ms | 322 ms | 1,681 ms | 40.1 s |
| | | mlx-audio | 42.1 ms | 84.1 ms | 1,433 ms | 298 ms | 1,559 ms | 43.2 s |

The tower alone hears 53 seconds of sound in a second at 1 s, 131 at 2.5 s, 316 at 10 s, 594 at
30 s and 691 at 67 s (mlx-audio: 52, 123, 372, 655, 801); the decoder alone 31, 31, 42, 41 and
44 (mlx-audio: 30, 31, 45, 47, 47). The decoder's time is the prompt (13 rows a second of sound)
and then the text, 5.0 ms a token on the long sound (mlx-audio 4.7).

So a sound up to a few seconds is as fast as in mlx-audio, and a longer one 8% to 13% slower:
the tower's second pass over the rows that do not fill a window, and the decoder through the
batcher against a loop with nothing else to schedule.

Memory, MLX's peak during a case: 3.87 GiB for the second of tones, 3.91 at 2.5 s, 3.96 at 10 s,
4.25 at 30 s, 4.57 at 67 s; mlx-audio 3.16, 3.20, 3.37, 3.73, 3.93. The weights are 2.29 GiB
(2.30 in mlx-audio). Between requests 3.17 GiB stay held here: the weights and 0.88 GiB that the
batcher keeps (the blocks of its cache with the prompts in them; not taken apart further).

## 7. Not done

- Hearing a sound while it arrives (the reference's `stream_transcribe`).
- The forced aligner (`Qwen3-ForcedAligner`, word timestamps): its checkpoints are refused
  (`thinker_config.model_type` `qwen3_forced_aligner`).
- Several sounds in one call of the tower: each sound is a call. Several requests decode
  together in the batcher as any others.
- Resampling and file formats: samples at 16 kHz in.
- Checkpoints other than `mlx-community/Qwen3-ASR-1.7B-8bit` were not run. The 0.6B model and
  the other quantizations have the same names and configuration keys by the reference's code;
  that they load and agree is not measured.
- Speed with several requests at once, and anything faster than the reference's arithmetic
  (the tower in bfloat16, the remainder of a window without a second pass).
- Chunks of other than 100 frames (`n_window` other than 50) are computed, each chunk giving
  what its convolutions leave, but have no reference: mlx-audio's count of rows is written for
  100.
- Adapters.
