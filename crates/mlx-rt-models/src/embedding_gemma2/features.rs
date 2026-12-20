//! Sound to what the audio tower reads: log-mel features, computed on the host, on any thread.
//!
//! Written to give the numbers of the feature extractor the checkpoint names,
//! `Gemma4AudioFeatureExtractor`, as mlx-vlm 0.8.3 has it (MIT license,
//! <https://github.com/Blaizzy/mlx-vlm>; `mlx_vlm/models/gemma4/audio_feature_extractor.py`) with
//! the mel filters of Hugging Face transformers (`audio_utils.mel_filter_bank`, version 5.27.1;
//! Apache License 2.0, <https://github.com/huggingface/transformers>): frames of `frame_length`
//! samples every `hop_length` samples, the first one centred on the sound's first sample, under
//! a periodic Hann window; the size (not the power) of each frequency of a transform of
//! `fft_length`; triangular filters on the HTK mel scale, not normalized; the natural logarithm
//! of each filter's sum plus `mel_floor`.
//!
//! The reference pads a sound with silence to a multiple of 128 samples and marks the frames
//! that reach into the padding as not valid; the tower then leaves them out. A frame that is
//! valid reads no padding, so only the valid frames are computed here, from the sound as it is.
//!
//! The sound is 16 kHz, one channel, samples in -1 to 1. Reading files and resampling are the
//! program's.
//!
//! As in the reference, the samples, the window and their product are single precision, the
//! sizes of the frequencies are rounded to single precision, and the filters' sums and their
//! logarithm are double precision. The transform is computed in double precision and rounded,
//! where the reference's is single precision throughout: a feature can differ from the
//! reference's in its last bits.
use mlx_rt::{Error, Result};
use serde_json::Value;

use crate::fourier::{Complex, Fourier};

/// The numbers of the checkpoint's feature extractor the features depend on.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureOptions {
    /// Samples a second the model hears: 16,000
    pub sampling_rate: u32,
    /// Samples of a frame: 320
    pub frame_length: usize,
    /// Samples from one frame to the next: 160
    pub hop_length: usize,
    /// Samples a frame is transformed over, the frame followed by zeros: 512
    pub fft_length: usize,
    /// Mel filters, the features of a frame: 128
    pub mel_bins: usize,
    /// Where the lowest filter begins, in hertz: 0
    pub min_frequency: f64,
    /// Where the highest filter ends, in hertz: 8,000
    pub max_frequency: f64,
    /// Added to a filter's sum before its logarithm: 0.001
    pub mel_floor: f64,
    /// How much of the sample before is taken from each sample: 0, none
    pub preemphasis: f64,
    /// Whether a frame's first sample is scaled rather than reduced by the sample before the
    /// frame, as HTK does it
    pub preemphasis_htk: bool,
    /// What every sample is multiplied by: 1
    pub input_scale: f64,
    /// The samples of a sound that are read; the rest is dropped: 480,000, half a minute
    pub longest: usize,
}

impl Default for FeatureOptions {
    /// Those of the published checkpoint.
    fn default() -> Self {
        FeatureOptions {
            sampling_rate: 16000,
            frame_length: 320,
            hop_length: 160,
            fft_length: 512,
            mel_bins: 128,
            min_frequency: 0.0,
            max_frequency: 8000.0,
            mel_floor: 1e-3,
            preemphasis: 0.0,
            preemphasis_htk: true,
            input_scale: 1.0,
            longest: 480_000,
        }
    }
}

impl FeatureOptions {
    /// Reads the text of a `preprocessor_config.json`, or of a `processor_config.json` with the
    /// extractor under `feature_extractor`; what it does not say is as in the published
    /// checkpoint. Noise added to the sound and a normalization of each filter, which the
    /// published checkpoint does not use, are errors.
    pub fn from_json(text: &str) -> Result<FeatureOptions> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("the feature extractor: {e}")))?;
        let root = if root["feature_extractor"].is_object() { &root["feature_extractor"] } else { &root };
        let defaults = FeatureOptions::default();
        let count = |key: &str, otherwise: usize| root[key].as_u64().map_or(otherwise, |v| v as usize);
        let number = |key: &str, otherwise: f64| root[key].as_f64().unwrap_or(otherwise);
        if number("dither", 0.0) != 0.0 {
            return Err(Error::new("the feature extractor: noise added to the sound (dither) is not written here"));
        }
        if !root["per_bin_mean"].is_null() || !root["per_bin_stddev"].is_null() {
            return Err(Error::new("the feature extractor: a mean or a deviation per filter is not written here"));
        }
        let frame_length = count("frame_length", defaults.frame_length);
        // the reference's own rule for a configuration that does not say: the next power of two,
        // twice that with `fft_overdrive`
        let mut fft_length = frame_length.max(1).next_power_of_two();
        if root["fft_overdrive"].as_bool().unwrap_or(false) {
            fft_length *= 2;
        }
        Ok(FeatureOptions {
            sampling_rate: count("sampling_rate", defaults.sampling_rate as usize) as u32,
            frame_length,
            hop_length: count("hop_length", defaults.hop_length),
            fft_length: count("fft_length", fft_length),
            mel_bins: count("feature_size", defaults.mel_bins),
            min_frequency: number("min_frequency", defaults.min_frequency),
            max_frequency: number("max_frequency", defaults.max_frequency),
            mel_floor: number("mel_floor", defaults.mel_floor),
            preemphasis: number("preemphasis", defaults.preemphasis),
            preemphasis_htk: root["preemphasis_htk_flavor"].as_bool().unwrap_or(defaults.preemphasis_htk),
            input_scale: number("input_scale_factor", defaults.input_scale),
            longest: defaults.longest,
        })
    }
}

/// The log-mel features of one sound: `values[frame * mel_bins + bin]`, a row per frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// The mel filters: the columns
    pub mel_bins: usize,
    /// One for every `hop_length` samples of the sound
    pub frames: usize,
    /// `frames * mel_bins` numbers, a frame's filters together
    pub values: Vec<f32>,
}

impl Features {
    /// The soft tokens the tower makes of these frames: a quarter of them, rounded up twice.
    pub fn soft_tokens(&self) -> usize {
        soft_tokens(self.frames)
    }
}

/// The rows two convolutions of kernel 3, stride 2 and padding 1 leave of `frames` frames.
pub fn soft_tokens(frames: usize) -> usize {
    (0..2).fold(frames, |length, _| length.div_ceil(2))
}

/// The HTK mel scale.
fn hertz_to_mel(hertz: f64) -> f64 {
    2595.0 * (1.0 + hertz / 700.0).log10()
}

fn mel_to_hertz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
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

/// The triangular filters between the two frequencies, of height one (transformers'
/// `mel_filter_bank` with no `norm` and the `htk` scale).
fn mel_filters(options: &FeatureOptions) -> Vec<Filter> {
    let bins = options.fft_length / 2 + 1;
    let centers: Vec<f64> =
        linspace(hertz_to_mel(options.min_frequency), hertz_to_mel(options.max_frequency), options.mel_bins + 2)
            .into_iter()
            .map(mel_to_hertz)
            .collect();
    let frequencies = linspace(0.0, (options.sampling_rate / 2) as f64, bins);
    (0..options.mel_bins)
        .map(|mel| {
            let (low, peak, high) = (centers[mel], centers[mel + 1], centers[mel + 2]);
            let weights: Vec<f64> = frequencies
                .iter()
                .map(|&f| {
                    let down = -(low - f) / (peak - low);
                    let up = (high - f) / (high - peak);
                    down.min(up).max(0.0)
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
    window: Vec<f32>,
    filters: Vec<Filter>,
    fourier: Fourier,
}

impl Extractor {
    /// For the features `options` describes.
    pub fn new(options: &FeatureOptions) -> Result<Extractor> {
        let o = options;
        if o.frame_length < 2
            || o.hop_length == 0
            || o.mel_bins == 0
            || o.sampling_rate < 2
            || o.fft_length < o.frame_length
            || !(o.min_frequency >= 0.0 && o.max_frequency > o.min_frequency)
            || !o.mel_floor.is_finite()
            || !o.preemphasis.is_finite()
            || !o.input_scale.is_finite()
        {
            return Err(Error::new(format!("features of {options:?}")));
        }
        // a Hann window of one period, in single precision as the reference makes it
        let turn = (2.0 * std::f64::consts::PI) as f32;
        let window = (0..o.frame_length).map(|n| 0.5 - 0.5 * (turn * n as f32 / o.frame_length as f32).cos()).collect();
        Ok(Extractor { options: o.clone(), window, filters: mel_filters(o), fourier: Fourier::new(o.fft_length) })
    }

    /// What the features are made with.
    pub fn options(&self) -> &FeatureOptions {
        &self.options
    }

    /// The frames a sound of `samples` samples gives: those whose last sample is in the sound,
    /// the first frame beginning half a frame before the sound. Of a sound longer than
    /// [`FeatureOptions::longest`], the frames of that many samples.
    pub fn frames(&self, samples: usize) -> usize {
        let FeatureOptions { frame_length, hop_length, longest, .. } = self.options;
        let after = frame_length - frame_length / 2;
        match samples.min(longest) {
            samples if samples > after => (samples - after - 1) / hop_length + 1,
            _ => 0,
        }
    }

    /// The soft tokens a sound of `samples` samples becomes: what a row holds as placeholders.
    pub fn soft_tokens(&self, samples: usize) -> usize {
        soft_tokens(self.frames(samples))
    }

    /// The features of `samples`: one channel at [`FeatureOptions::sampling_rate`], in -1 to 1.
    /// A sound must have at least one frame (more than half a frame of samples); what is past
    /// [`FeatureOptions::longest`] is not read.
    pub fn log_mel(&self, samples: &[f32]) -> Result<Features> {
        let o = &self.options;
        let (frame_length, hop_length, mel_bins) = (o.frame_length, o.hop_length, o.mel_bins);
        let samples = &samples[..samples.len().min(o.longest)];
        let frames = self.frames(samples.len());
        if frames == 0 {
            return Err(Error::new(format!(
                "a sound of {} samples: it takes more than {} for one frame of features",
                samples.len(),
                frame_length - frame_length / 2
            )));
        }
        if let Some(at) = samples.iter().position(|sample| !sample.is_finite()) {
            return Err(Error::new(format!("sample {at} of the sound is not a number")));
        }
        let before = frame_length / 2;
        let scale = o.input_scale as f32;
        // sample `i` of the sound with half a frame of silence before it
        let padded = |i: usize| -> f32 {
            match i.checked_sub(before) {
                Some(at) if o.input_scale != 1.0 => samples[at] * scale,
                Some(at) => samples[at],
                None => 0.0,
            }
        };
        let emphasis = o.preemphasis as f32;
        let bins = o.fft_length / 2 + 1;
        let mut log = vec![0f32; frames * mel_bins];
        // one sample more than a frame: the reference cuts frames of that length and drops a
        // sample of each, which one depends on the preemphasis
        let mut cut = vec![0f32; frame_length + 1];
        let mut frame = vec![0f64; o.fft_length];
        let mut spectrum = vec![Complex::default(); o.fft_length];
        let mut sizes = vec![0f64; bins];
        for t in 0..frames {
            for (n, value) in cut.iter_mut().enumerate() {
                *value = padded(t * hop_length + n);
            }
            for n in 0..frame_length {
                let sample = if o.preemphasis <= 0.0 {
                    cut[n]
                } else if !o.preemphasis_htk {
                    cut[n + 1] - emphasis * cut[n]
                } else if n == 0 {
                    cut[0] * (1.0 - emphasis)
                } else {
                    cut[n] - emphasis * cut[n - 1]
                };
                frame[n] = (sample * self.window[n]) as f64;
            }
            self.fourier.forward(&frame, &mut spectrum);
            for (bin, value) in sizes.iter_mut().enumerate() {
                *value = (spectrum[bin].re as f32).hypot(spectrum[bin].im as f32) as f64;
            }
            for (mel, filter) in self.filters.iter().enumerate() {
                let energy: f64 =
                    filter.weights.iter().zip(&sizes[filter.first..]).map(|(weight, size)| weight * size).sum();
                log[t * mel_bins + mel] = (energy + o.mel_floor).ln() as f32;
            }
        }
        Ok(Features { mel_bins, frames, values: log })
    }

    /// The features of 16-bit samples, each divided by 32,768.
    pub fn log_mel_pcm16(&self, samples: &[i16]) -> Result<Features> {
        let kept = &samples[..samples.len().min(self.options.longest)];
        let floats: Vec<f32> = kept.iter().map(|&sample| sample as f32 / 32768.0).collect();
        self.log_mel(&floats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_and_soft_tokens_of_a_length() {
        let extractor = Extractor::new(&FeatureOptions::default()).unwrap();
        // the reference: a frame is valid when the sample after its last is in the sound
        for (samples, frames) in [(0, 0), (160, 0), (161, 1), (320, 1), (321, 2), (16000, 99), (16001, 100)] {
            assert_eq!(extractor.frames(samples), frames, "{samples} samples");
        }
        assert_eq!(extractor.frames(480_000), 2999);
        assert_eq!(extractor.frames(1_000_000), 2999);
        assert_eq!(soft_tokens(1), 1);
        assert_eq!(soft_tokens(99), 25);
        assert_eq!(soft_tokens(100), 25);
        assert_eq!(soft_tokens(101), 26);
        assert_eq!(soft_tokens(2999), 750);
    }

    #[test]
    fn a_tone_lights_its_filter() {
        let options = FeatureOptions::default();
        let extractor = Extractor::new(&options).unwrap();
        let tone: Vec<f32> =
            (0..8000).map(|n| (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / 16000.0).sin() * 0.5).collect();
        let features = extractor.log_mel(&tone).unwrap();
        assert_eq!((features.frames, features.mel_bins), (49, 128));
        assert_eq!(features.values.len(), 49 * 128);
        // the loudest filter of a frame in the middle holds 1,000 Hz
        let frame = &features.values[20 * 128..21 * 128];
        let loudest = (0..128).max_by(|&a, &b| frame[a].total_cmp(&frame[b])).unwrap();
        let centers: Vec<f64> =
            linspace(hertz_to_mel(0.0), hertz_to_mel(8000.0), 130).into_iter().map(mel_to_hertz).collect();
        assert!(centers[loudest] < 1000.0 && 1000.0 < centers[loudest + 2], "filter {loudest}");
        // silence is the logarithm of the floor
        let silence = extractor.log_mel(&[0.0; 4000]).unwrap();
        assert!(silence.values.iter().all(|&v| (v - (1e-3f32).ln()).abs() < 1e-6));
    }

    #[test]
    fn what_is_refused() {
        let extractor = Extractor::new(&FeatureOptions::default()).unwrap();
        assert!(extractor.log_mel(&[0.0; 160]).is_err());
        assert!(extractor.log_mel(&[f32::NAN; 400]).is_err());
        assert!(FeatureOptions::from_json(r#"{"dither": 0.1}"#).is_err());
        assert!(FeatureOptions::from_json(r#"{"per_bin_mean": [0.0]}"#).is_err());
        let read =
            FeatureOptions::from_json(r#"{"feature_extractor": {"feature_size": 64, "frame_length": 400}}"#).unwrap();
        assert_eq!((read.mel_bins, read.frame_length, read.fft_length), (64, 400, 512));
    }
}
