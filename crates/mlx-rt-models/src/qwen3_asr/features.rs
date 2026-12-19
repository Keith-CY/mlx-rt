//! Sound to what the audio tower reads: Whisper's log-mel features, computed on the host in
//! double precision, on any thread.
//!
//! Written to give the numbers of Hugging Face transformers' `WhisperFeatureExtractor` on its
//! NumPy path (`feature_extraction_whisper.py` and `audio_utils.py`, version 5.27.1; Apache
//! License 2.0, <https://github.com/huggingface/transformers>), which is what mlx-audio feeds the
//! model: the samples padded by reflection, frames of `n_fft` samples under a periodic Hann
//! window every `hop_length` samples, the power of each frequency, Slaney's mel filters, `log10`,
//! the last frame dropped, everything held to 8 below the largest value, then `(x + 4) / 4`.
//!
//! The sound is 16 kHz, one channel, samples in -1 to 1. Reading files and resampling are the
//! program's.
use mlx_rt::{Error, Result};
use serde_json::Value;

/// The numbers of `preprocessor_config.json` the features depend on.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureOptions {
    /// Samples a second the model hears: 16,000
    pub sampling_rate: u32,
    /// Samples a frame is transformed over: 400
    pub n_fft: usize,
    /// Samples from one frame to the next: 160
    pub hop_length: usize,
    /// Mel filters, the rows of the features: 128
    pub mel_bins: usize,
}

impl Default for FeatureOptions {
    /// Those of the published checkpoints.
    fn default() -> Self {
        FeatureOptions { sampling_rate: 16000, n_fft: 400, hop_length: 160, mel_bins: 128 }
    }
}

impl FeatureOptions {
    /// Reads the text of a `preprocessor_config.json`; what it does not say is as in the
    /// published checkpoints.
    pub fn from_json(text: &str) -> Result<FeatureOptions> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("preprocessor_config.json: {e}")))?;
        let defaults = FeatureOptions::default();
        let number = |key: &str, otherwise: usize| root[key].as_u64().map_or(otherwise, |v| v as usize);
        Ok(FeatureOptions {
            sampling_rate: number("sampling_rate", defaults.sampling_rate as usize) as u32,
            n_fft: number("n_fft", defaults.n_fft),
            hop_length: number("hop_length", defaults.hop_length),
            mel_bins: number("feature_size", defaults.mel_bins),
        })
    }
}

/// The log-mel features of one sound: `values[bin * frames + frame]`, a row per mel filter.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// The mel filters: the rows
    pub mel_bins: usize,
    /// One for every `hop_length` samples of the sound
    pub frames: usize,
    /// `mel_bins * frames` numbers, a filter's frames together
    pub values: Vec<f32>,
}

/// A complex number in double precision.
#[derive(Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn mul(self, other: Complex) -> Complex {
        Complex { re: self.re * other.re - self.im * other.im, im: self.re * other.im + self.im * other.re }
    }
}

/// The discrete Fourier transform of a fixed length, any length: the length is taken apart
/// into its prime factors and the transform into smaller ones, one factor at a time.
struct Fourier {
    length: usize,
    /// Smallest last: the first split is by the largest factor
    factors: Vec<usize>,
    /// `exp(-2 pi i k / length)` for every `k`
    turns: Vec<Complex>,
}

impl Fourier {
    fn new(length: usize) -> Fourier {
        let (mut factors, mut rest, mut factor) = (Vec::new(), length, 2);
        while rest > 1 {
            while rest % factor == 0 {
                factors.push(factor);
                rest /= factor;
            }
            factor += 1;
        }
        factors.reverse();
        let turns = (0..length)
            .map(|k| {
                let angle = -2.0 * std::f64::consts::PI * k as f64 / length as f64;
                Complex { re: angle.cos(), im: angle.sin() }
            })
            .collect();
        Fourier { length, factors, turns }
    }

    /// The transform of `input[offset], input[offset + stride], ...` (`out.len()` of them) into
    /// `out`, splitting by `factors[0]`.
    fn work(&self, input: &[f64], offset: usize, stride: usize, factors: &[usize], out: &mut [Complex]) {
        let count = out.len();
        let Some((&parts, rest)) = factors.split_first() else {
            out[0] = Complex { re: input[offset], im: 0.0 };
            return;
        };
        let each = count / parts;
        for (part, chunk) in out.chunks_mut(each).enumerate() {
            self.work(input, offset + part * stride, stride * parts, rest, chunk);
        }
        // `turns` are for the whole length: this level's are every `step`th
        let step = self.length / count;
        let mut column = [Complex::default(); 8];
        let mut wide;
        let column: &mut [Complex] = if parts <= 8 {
            &mut column[..parts]
        } else {
            wide = vec![Complex::default(); parts];
            &mut wide
        };
        for k in 0..each {
            for (part, value) in column.iter_mut().enumerate() {
                *value = out[part * each + k];
            }
            for part in 0..parts {
                let bin = part * each + k;
                let mut sum = column[0];
                for (q, value) in column.iter().enumerate().skip(1) {
                    let turned = value.mul(self.turns[(q * bin * step) % self.length]);
                    sum.re += turned.re;
                    sum.im += turned.im;
                }
                out[bin] = sum;
            }
        }
    }

    /// The transform of `input`, real, of the length this was made for.
    fn forward(&self, input: &[f64], out: &mut [Complex]) {
        self.work(input, 0, 1, &self.factors, out);
    }
}

/// Slaney's mel scale: linear up to 1,000 Hz, logarithmic above.
fn hertz_to_mel(hertz: f64) -> f64 {
    if hertz >= 1000.0 {
        15.0 + (hertz / 1000.0).ln() * (27.0 / 6.4f64.ln())
    } else {
        3.0 * hertz / 200.0
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// `count` numbers from `start` to `stop`, both included, as NumPy's `linspace` computes them.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let mut out: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
    out[count - 1] = stop;
    out
}

/// One mel filter: its weights for the frequencies from `first` on.
struct Filter {
    first: usize,
    weights: Vec<f64>,
}

/// The triangular filters from 0 Hz to half the sampling rate, each scaled to a constant area
/// (transformers' `mel_filter_bank` with `norm` and `mel_scale` both `slaney`).
fn mel_filters(options: &FeatureOptions) -> Vec<Filter> {
    let bins = options.n_fft / 2 + 1;
    let top = (options.sampling_rate / 2) as f64;
    let centers: Vec<f64> =
        linspace(hertz_to_mel(0.0), hertz_to_mel(top), options.mel_bins + 2).into_iter().map(mel_to_hertz).collect();
    let frequencies = linspace(0.0, top, bins);
    (0..options.mel_bins)
        .map(|mel| {
            let (low, peak, high) = (centers[mel], centers[mel + 1], centers[mel + 2]);
            let scale = 2.0 / (high - low);
            let weights: Vec<f64> = frequencies
                .iter()
                .map(|&f| {
                    let down = -(low - f) / (peak - low);
                    let up = (high - f) / (high - peak);
                    down.min(up).max(0.0) * scale
                })
                .collect();
            let first = weights.iter().position(|&w| w != 0.0).unwrap_or(0);
            let last = weights.iter().rposition(|&w| w != 0.0).map_or(first, |last| last + 1);
            Filter { first, weights: weights[first..last].to_vec() }
        })
        .collect()
}

/// Makes the features of sounds: the window, the filters and the transform, made once. `Send`
/// and `Sync`, with nothing of MLX in it: features are computed on any thread.
pub struct Extractor {
    options: FeatureOptions,
    window: Vec<f64>,
    filters: Vec<Filter>,
    fourier: Fourier,
}

impl Extractor {
    /// For the features `options` describes.
    pub fn new(options: &FeatureOptions) -> Result<Extractor> {
        if options.n_fft < 2 || options.hop_length == 0 || options.mel_bins == 0 || options.sampling_rate < 2 {
            return Err(Error::new(format!("features of {options:?}")));
        }
        let length = options.n_fft;
        // a Hann window of one period: the next would start where this one ends
        let window =
            (0..length).map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / length as f64).cos()).collect();
        Ok(Extractor { options: options.clone(), window, filters: mel_filters(options), fourier: Fourier::new(length) })
    }

    /// What the features are made with.
    pub fn options(&self) -> &FeatureOptions {
        &self.options
    }

    /// The frames `samples` samples give: one for every `hop_length` of them.
    pub fn frames(&self, samples: usize) -> usize {
        samples / self.options.hop_length
    }

    /// The features of `samples`: one channel at [`FeatureOptions::sampling_rate`], in -1 to 1.
    /// A sound must be longer than half a frame (200 samples), which the padding at its ends
    /// mirrors, and has at least one frame.
    pub fn log_mel(&self, samples: &[f32]) -> Result<Features> {
        let FeatureOptions { n_fft, hop_length, mel_bins, .. } = self.options;
        let half = n_fft / 2;
        let frames = self.frames(samples.len());
        if samples.len() <= half || frames == 0 {
            return Err(Error::new(format!(
                "a sound of {} samples: it takes more than {} for one frame of features",
                samples.len(),
                half.max(hop_length - 1)
            )));
        }
        if let Some(at) = samples.iter().position(|sample| !sample.is_finite()) {
            return Err(Error::new(format!("sample {at} of the sound is not a number")));
        }
        // sample `i` of the sound padded by `half` at both ends, each end mirrored without
        // repeating its last sample
        let count = samples.len();
        let padded = |i: usize| -> f64 {
            let at = if i < half {
                half - i
            } else if i >= half + count {
                2 * count + half - i - 2
            } else {
                i - half
            };
            samples[at] as f64
        };
        let bins = n_fft / 2 + 1;
        let mut log = vec![0f32; mel_bins * frames];
        let mut frame = vec![0f64; n_fft];
        let mut spectrum = vec![Complex::default(); n_fft];
        let mut power = vec![0f64; bins];
        let mut most = f32::NEG_INFINITY;
        // the reference transforms one frame more and drops it
        for t in 0..frames {
            for (n, value) in frame.iter_mut().enumerate() {
                *value = padded(t * hop_length + n) * self.window[n];
            }
            self.fourier.forward(&frame, &mut spectrum);
            for (bin, value) in power.iter_mut().enumerate() {
                // the reference keeps the spectrum in single precision and squares its size
                // in double
                let size = (spectrum[bin].re as f32 as f64).hypot(spectrum[bin].im as f32 as f64);
                *value = size * size;
            }
            for (mel, filter) in self.filters.iter().enumerate() {
                let energy: f64 =
                    filter.weights.iter().zip(&power[filter.first..]).map(|(weight, power)| weight * power).sum();
                let value = energy.max(1e-10).log10() as f32;
                most = most.max(value);
                log[mel * frames + t] = value;
            }
        }
        let floor = most - 8.0;
        for value in &mut log {
            *value = (value.max(floor) + 4.0) / 4.0;
        }
        Ok(Features { mel_bins, frames, values: log })
    }

    /// The features of 16-bit samples, each divided by 32,768.
    pub fn log_mel_pcm16(&self, samples: &[i16]) -> Result<Features> {
        let floats: Vec<f32> = samples.iter().map(|&sample| sample as f32 / 32768.0).collect();
        self.log_mel(&floats)
    }
}

/// Where to cut a long sound into pieces of at most `longest` samples, as mlx-audio's
/// `split_audio_into_chunks` cuts it: near each multiple of `longest`, at the quietest tenth of
/// a second within `search` samples before and after it, and never less than a second
/// (`sampling_rate` samples) after the cut before. The ranges cover the sound in order. Each
/// piece is a sound of its own to the model: a request with its own features and its own text.
/// The reference then pads a piece shorter than a second with silence to a second, and so does
/// a caller that wants its texts.
///
/// The reference cuts at 1,200 seconds and searches 5 seconds either way.
pub fn cut(samples: &[f32], sampling_rate: usize, longest: usize, search: usize) -> Vec<std::ops::Range<usize>> {
    let total = samples.len();
    if total <= longest || longest == 0 {
        return std::iter::once(0..total).collect();
    }
    let window = sampling_rate / 10;
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < total {
        let end = (start + longest).min(total);
        if end >= total {
            pieces.push(start..total);
            break;
        }
        let from = start.max(end.saturating_sub(search));
        let to = total.min(end + search);
        let mut at = end;
        if window > 0 && to - from > window {
            // the energy of every `window` samples in a row, each summed on its own: silence
            // sums to exactly nothing wherever it is
            let energy =
                |i: usize| -> f64 { samples[from + i..from + i + window].iter().map(|&s| (s * s) as f64).sum() };
            let (mut least, mut least_at) = (energy(0), 0);
            for i in 1..=(to - from - window) {
                let sum = energy(i);
                if sum < least {
                    (least, least_at) = (sum, i);
                }
            }
            at = from + least_at + window / 2;
        }
        let at = at.max(start + sampling_rate).min(total);
        pieces.push(start..at);
        start = at;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform against the sum it stands for, at Whisper's length and at awkward ones.
    #[test]
    fn the_transform_is_the_sum() {
        for length in [400usize, 1, 2, 7, 12, 30, 97] {
            let fourier = Fourier::new(length);
            let input: Vec<f64> = (0..length).map(|n| ((n * n) as f64 * 0.37).sin() + 0.25 * n as f64).collect();
            let mut out = vec![Complex::default(); length];
            fourier.forward(&input, &mut out);
            for (k, got) in out.iter().enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for (n, x) in input.iter().enumerate() {
                    let angle = -2.0 * std::f64::consts::PI * ((k * n) % length) as f64 / length as f64;
                    re += x * angle.cos();
                    im += x * angle.sin();
                }
                let scale = 1.0 + re.abs() + im.abs();
                assert!((got.re - re).abs() < 1e-9 * scale && (got.im - im).abs() < 1e-9 * scale, "{length}: bin {k}");
            }
        }
    }

    #[test]
    fn frames_and_what_is_too_short() {
        let extractor = Extractor::new(&FeatureOptions::default()).unwrap();
        let features = extractor.log_mel(&vec![0.0; 16000]).unwrap();
        assert_eq!((features.mel_bins, features.frames, features.values.len()), (128, 100, 12800));
        // silence: every value at the floor, log10(1e-10), (-10 + 4) / 4
        assert!(features.values.iter().all(|&v| v == -1.5));
        assert_eq!(extractor.log_mel(&vec![0.1; 16159]).unwrap().frames, 100);
        assert_eq!(extractor.log_mel(&vec![0.1; 201]).unwrap().frames, 1);
        assert!(extractor.log_mel(&vec![0.1; 200]).is_err());
        assert!(extractor.log_mel(&[0.0, f32::NAN]).is_err());
        assert_eq!(extractor.log_mel_pcm16(&vec![-32768; 320]).unwrap().frames, 2);
    }

    #[test]
    fn a_tone_lights_its_filter() {
        let extractor = Extractor::new(&FeatureOptions::default()).unwrap();
        let tone: Vec<f32> =
            (0..16000).map(|n| (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / 16000.0).sin() * 0.5).collect();
        let features = extractor.log_mel(&tone).unwrap();
        let column: Vec<f32> = (0..128).map(|mel| features.values[mel * 100 + 50]).collect();
        let best = (0..128).max_by(|&a, &b| column[a].total_cmp(&column[b])).unwrap();
        // 1,000 Hz is mel 15 of Slaney's scale, and the filters' centers run from 0 to mel
        // 45.25 (8,000 Hz) in 129 steps
        assert_eq!(best, (15.0f64 / (hertz_to_mel(8000.0) / 129.0)).round() as usize - 1);
        // everything else is held to 8 below the peak: 2 after the scaling
        assert!(column.iter().all(|&v| v >= column[best] - 2.0));
    }

    #[test]
    fn options_from_the_checkpoints_file() {
        let options = FeatureOptions::from_json(
            r#"{"feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 80, "hop_length": 160, "n_fft": 400}"#,
        )
        .unwrap();
        assert_eq!(options, FeatureOptions { mel_bins: 80, ..FeatureOptions::default() });
    }

    #[test]
    fn a_long_sound_is_cut_where_it_is_quiet() {
        let rate = 1000;
        // loud, with a quiet tenth of a second from 4,300 and another from 9,800
        let mut samples = vec![0.5f32; 12_000];
        for quiet in [4300..4400, 9800..9900] {
            samples[quiet].fill(0.0);
        }
        let whole = cut(&samples, rate, 20_000, 500);
        assert_eq!((whole.len(), whole[0].clone()), (1, 0..12_000));
        // within 800 of 5,000 the first quiet stretch, within 800 of 4,350 + 5,000 the second;
        // the rest is short enough
        let pieces = cut(&samples, rate, 5000, 800);
        assert_eq!(pieces, [0..4350, 4350..9850, 9850..12_000]);
        assert_eq!(pieces.first().unwrap().start, 0);
        assert_eq!(pieces.last().unwrap().end, 12_000);
        assert!(pieces.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert!(pieces.iter().all(|piece| piece.len() <= 5000 + 800 && piece.len() >= rate.min(piece.len())));
        // a piece is never shorter than a second, whatever is quiet
        let silent = vec![0.0f32; 5000];
        assert!(cut(&silent, rate, 1200, 5000).iter().rev().skip(1).all(|piece| piece.len() >= rate));
    }
}
