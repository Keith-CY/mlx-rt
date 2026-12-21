//! The bytes of a WAV file to samples: one channel, at the rate a model hears at, −1…1. What an
//! engine does with a sound it is sent before the features of an audio model (`embedding_gemma2`,
//! `qwen3_asr`) are made.
//!
//! WAV alone: integers of 8, 16, 24 and 32 bits and floats of 32 and 64, with the plain header
//! and the extensible one. The channels are averaged into one, then the rate is changed by a
//! rational factor with a polyphase filter: a low-pass sinc under a Kaiser window, 64 zero
//! crossings a side, roll-off 0.9476 and β 14.77 (the numbers of librosa's `kaiser_best`), the
//! sound continued at both ends with its first and last sample.
//!
//! [`decode`] reads the header first: a rate outside [`RATES`] or in too odd a ratio to the
//! target is unreadable, a sound longer than the caller allows is too long by its count of
//! frames, and only then are the samples read.

/// Why a sound gives no samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Not a WAV file that is read here, or its rate is not one that is taken
    Unreadable,
    /// Longer than the caller allows
    TooLong,
}

/// The rates a file may have: the usual ones, 8 kHz to 384 kHz, are all inside.
pub const RATES: std::ops::RangeInclusive<usize> = 4_000..=384_000;
/// The file's rate and the target's, reduced by what they share, may neither be more than this:
/// the filter is as long in proportion. The largest among the usual rates is 640 (11025 Hz to
/// 16 kHz).
pub const LARGEST_TERM: usize = 8_192;

/// The zero crossings a side of the low-pass filter, its roll-off, and the Kaiser window's β
const ZEROS: usize = 64;
const ROLLOFF: f64 = 0.947_593_716_739_959_6;
const BETA: f64 = 14.769_656_459_379_492;

/// What a file's header says: the format code (1 integers, 3 floats), the channels, the rate,
/// the bits of a sample, and the frames the file really has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub code: usize,
    pub channels: usize,
    pub rate: usize,
    pub bits: usize,
    pub frames: usize,
    /// The byte the samples start at
    offset: usize,
}

fn u16_at(bytes: &[u8], at: usize) -> usize {
    usize::from(bytes[at]) | usize::from(bytes[at + 1]) << 8
}

fn u32_at(bytes: &[u8], at: usize) -> usize {
    u16_at(bytes, at) | u16_at(bytes, at + 2) << 16
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Reads a WAV file's header, as far as its `data` chunk. The frames are counted from the bytes
/// the chunk really has, not from the length written in it.
pub fn header(bytes: &[u8]) -> Result<Header, Fault> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Fault::Unreadable);
    }
    // (format code, channels, rate, bits)
    let mut format: Option<(usize, usize, usize, usize)> = None;
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let (tag, size, body) = (&bytes[at..at + 4], u32_at(bytes, at + 4), at + 8);
        if tag == b"fmt " && size >= 16 && body + 16 <= bytes.len() {
            let mut code = u16_at(bytes, body);
            // the extensible header: the format code is in the sub-format
            if code == 0xFFFE && size >= 26 && body + 26 <= bytes.len() {
                code = u16_at(bytes, body + 24);
            }
            format = Some((code, u16_at(bytes, body + 2), u32_at(bytes, body + 4), u16_at(bytes, body + 14)));
        } else if tag == b"data" {
            let (code, channels, rate, bits) = format.ok_or(Fault::Unreadable)?;
            let known = matches!((code, bits), (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32) | (3, 64));
            if !known || channels == 0 || rate == 0 {
                return Err(Fault::Unreadable);
            }
            let frames = size.min(bytes.len() - body) / (bits / 8 * channels);
            return Ok(Header { code, channels, rate, bits, frames, offset: body });
        }
        // chunks are aligned to an even length
        at = body.checked_add(size + (size & 1)).ok_or(Fault::Unreadable)?;
    }
    Err(Fault::Unreadable)
}

/// The samples the header describes, the channels averaged.
fn mono(bytes: &[u8], header: &Header) -> Vec<f32> {
    let width = header.bits / 8;
    let one = |at: usize| -> f32 {
        match (header.code, header.bits) {
            (1, 8) => (f32::from(bytes[at]) - 128.0) / 128.0,
            (1, 16) => f32::from(i16::from_le_bytes([bytes[at], bytes[at + 1]])) / 32_768.0,
            (1, 24) => {
                // three bytes at the top of 32 bits, shifted down: the sign comes with them
                (i32::from_le_bytes([0, bytes[at], bytes[at + 1], bytes[at + 2]]) >> 8) as f32 / 8_388_608.0
            }
            (1, 32) => {
                let value = i32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                (f64::from(value) / 2_147_483_648.0) as f32
            }
            (3, 32) => f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]),
            _ => {
                let mut eight = [0u8; 8];
                eight.copy_from_slice(&bytes[at..at + 8]);
                f64::from_le_bytes(eight) as f32
            }
        }
    };
    (0..header.frames)
        .map(|frame| {
            let first = header.offset + frame * header.channels * width;
            let sum: f32 = (0..header.channels).map(|channel| one(first + channel * width)).sum();
            if header.channels == 1 {
                sum
            } else {
                sum / header.channels as f32
            }
        })
        .collect()
}

/// How many samples `frames` frames at `rate` are at `target`, without making them.
pub fn resampled_count(frames: usize, rate: usize, target: usize) -> usize {
    if rate == target {
        return frames;
    }
    let shared = gcd(rate, target);
    (frames * (target / shared)).div_ceil(rate / shared)
}

/// The modified Bessel function of the first kind and order zero, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
    while term > sum * 1e-17 {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// The low-pass filter of a change of rate, at `up` times the first rate: it cuts off a little
/// under half the lower of the two rates, and its taps add up to 1.
fn lowpass(up: usize, down: usize) -> Vec<f64> {
    let widest = up.max(down);
    let taps = 2 * ZEROS * widest + 1;
    let cutoff = ROLLOFF / widest as f64;
    let centre = (taps - 1) as f64 / 2.0;
    let scale = bessel_i0(BETA);
    let mut filter: Vec<f64> = (0..taps)
        .map(|tap| {
            let from_centre = tap as f64 - centre;
            let x = cutoff * from_centre;
            let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
            let edge = from_centre / centre;
            cutoff * sinc * bessel_i0(BETA * (1.0 - edge * edge).max(0.0).sqrt()) / scale
        })
        .collect();
    let total: f64 = filter.iter().sum();
    filter.iter_mut().for_each(|tap| *tap /= total);
    filter
}

/// `samples` at `rate` as they sound at `target`, by a polyphase filter: output `m` is the
/// filter's output at place `m * down` of the sound at `up` times its rate, the filter centred
/// there. Outside the sound, its first and its last sample stand.
pub fn resample(samples: &[f32], rate: usize, target: usize) -> Vec<f32> {
    if rate == target || samples.is_empty() {
        return samples.to_vec();
    }
    let shared = gcd(rate, target);
    let (up, down) = ((target / shared) as i64, (rate / shared) as i64);
    let filter = lowpass(up as usize, down as usize);
    let half = (filter.len() as i64 - 1) / 2;
    let last = samples.len() as i64 - 1;
    let count = resampled_count(samples.len(), rate, target) as i64;
    (0..count)
        .map(|output| {
            // tap `centre - input * up` of the filter times sample `input`
            let centre = output * down + half;
            let first = (centre - (filter.len() as i64 - 1)).div_euclid(up)
                + i64::from((centre - (filter.len() as i64 - 1)).rem_euclid(up) != 0);
            let end = centre.div_euclid(up);
            let sum: f64 = (first..=end)
                .map(|input| f64::from(samples[input.clamp(0, last) as usize]) * filter[(centre - input * up) as usize])
                .sum();
            (sum * up as f64) as f32
        })
        .collect()
}

/// The bytes of a WAV file as samples of one channel at `target` hertz. A sound that is longer
/// than `max_seconds` at that rate, by more than 0.01 s, is [`Fault::TooLong`].
pub fn decode(bytes: &[u8], target: usize, max_seconds: f64) -> Result<Vec<f32>, Fault> {
    let header = header(bytes)?;
    if !RATES.contains(&header.rate) {
        return Err(Fault::Unreadable);
    }
    let shared = gcd(header.rate, target);
    if (header.rate / shared).max(target / shared) > LARGEST_TERM {
        return Err(Fault::Unreadable);
    }
    if resampled_count(header.frames, header.rate, target) as f64 > (max_seconds + 0.01) * target as f64 {
        return Err(Fault::TooLong);
    }
    Ok(resample(&mono(bytes, &header), header.rate, target))
}

/// A WAV file of `frames[frame][channel]`, −1…1, for tests and tools: `code` 1 writes integers
/// of `bits` bits (8, 16, 24, 32), 3 floats (32, 64); `extensible` writes the extensible header.
/// Nothing is checked: a code or a width that [`header`] does not read is written as asked.
pub fn encode(code: u16, bits: u16, rate: u32, frames: &[Vec<f64>], extensible: bool) -> Vec<u8> {
    let channels = frames.first().map_or(1, Vec::len) as u16;
    let mut data = Vec::new();
    for frame in frames {
        for &value in frame {
            match (code, bits) {
                (1, 8) => data.push((value * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8),
                (1, 16) => data.extend(((value * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16).to_le_bytes()),
                (1, 24) => {
                    let wide = (value * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    data.extend(&wide.to_le_bytes()[..3]);
                }
                (1, 32) => data.extend(
                    ((value * 2_147_483_648.0).round().clamp(-2_147_483_648.0, 2_147_483_647.0) as i32).to_le_bytes(),
                ),
                (3, 32) => data.extend((value as f32).to_le_bytes()),
                _ => data.extend(value.to_le_bytes()),
            }
        }
    }
    let width = bits / 8;
    let mut format = Vec::new();
    format.extend((if extensible { 0xFFFE } else { code }).to_le_bytes());
    format.extend(channels.to_le_bytes());
    format.extend(rate.to_le_bytes());
    format.extend((rate * u32::from(channels * width)).to_le_bytes());
    format.extend((channels * width).to_le_bytes());
    format.extend(bits.to_le_bytes());
    if extensible {
        // the extension's length, the valid bits, the channel mask, then the sub-format, whose
        // first two bytes are the format code
        format.extend(22u16.to_le_bytes());
        format.extend(bits.to_le_bytes());
        format.extend(0u32.to_le_bytes());
        format.extend(code.to_le_bytes());
        format.extend([0u8; 14]);
    }
    let mut out = Vec::new();
    out.extend(b"RIFF");
    out.extend(((4 + 8 + format.len() + 8 + data.len()) as u32).to_le_bytes());
    out.extend(b"WAVE");
    out.extend(b"fmt ");
    out.extend((format.len() as u32).to_le_bytes());
    out.extend(&format);
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sine of `hertz` for `seconds` at `rate`, one channel.
    fn tone(hertz: f64, rate: u32, seconds: f64) -> Vec<Vec<f64>> {
        (0..(f64::from(rate) * seconds) as usize)
            .map(|n| vec![0.5 * (2.0 * std::f64::consts::PI * hertz * n as f64 / f64::from(rate)).sin()])
            .collect()
    }

    #[test]
    fn every_sample_format_reads_the_same_sound() {
        let frames: Vec<Vec<f64>> = [0.0, 0.25, -0.5, 0.75, -1.0, 0.5].iter().map(|&v| vec![v]).collect();
        for (code, bits, tolerance) in
            [(1, 8, 1.0 / 128.0), (1, 16, 1e-4), (1, 24, 1e-6), (1, 32, 1e-7), (3, 32, 1e-7), (3, 64, 1e-7)]
        {
            for extensible in [false, true] {
                let file = encode(code, bits, 16_000, &frames, extensible);
                let head = header(&file).unwrap();
                assert_eq!(
                    (head.code, head.channels, head.rate, head.bits, head.frames),
                    (usize::from(code), 1, 16_000, usize::from(bits), 6)
                );
                let samples = decode(&file, 16_000, 30.0).unwrap();
                for (sample, frame) in samples.iter().zip(&frames) {
                    assert!((f64::from(*sample) - frame[0]).abs() <= tolerance, "{code} {bits}: {sample} {frame:?}");
                }
            }
        }
    }

    #[test]
    fn channels_are_averaged() {
        let frames = vec![vec![0.5, -0.5], vec![0.25, 0.75], vec![-1.0, 0.0]];
        let samples = decode(&encode(1, 16, 16_000, &frames, false), 16_000, 30.0).unwrap();
        for (sample, expected) in samples.iter().zip([0.0, 0.5, -0.5]) {
            assert!((sample - expected).abs() < 1e-4, "{sample} {expected}");
        }
    }

    #[test]
    fn what_is_not_a_readable_wav_is_refused() {
        let frames = tone(440.0, 16_000, 0.01);
        let good = encode(1, 16, 16_000, &frames, false);
        assert_eq!(decode(b"not a sound", 16_000, 30.0), Err(Fault::Unreadable));
        assert_eq!(decode(&good[..20], 16_000, 30.0), Err(Fault::Unreadable));
        // no data chunk, 12 bits, µ-law (format code 7)
        assert_eq!(decode(&good[..36], 16_000, 30.0), Err(Fault::Unreadable));
        assert_eq!(decode(&encode(1, 12, 16_000, &frames, false), 16_000, 30.0), Err(Fault::Unreadable));
        assert_eq!(decode(&encode(7, 8, 16_000, &frames, false), 16_000, 30.0), Err(Fault::Unreadable));
        // a rate outside the range, and one in too odd a ratio to 16000
        assert_eq!(decode(&encode(1, 16, 3_999, &frames, false), 16_000, 30.0), Err(Fault::Unreadable));
        assert_eq!(decode(&encode(1, 16, 384_001, &frames, false), 16_000, 30.0), Err(Fault::Unreadable));
        assert_eq!(decode(&encode(1, 16, 44_101, &frames, false), 16_000, 30.0), Err(Fault::Unreadable));
        assert!(decode(&encode(1, 16, 11_025, &frames, false), 16_000, 30.0).is_ok());
        // a data chunk that says it is longer than it is: read as far as it goes
        let mut short = good.clone();
        short.truncate(good.len() - 10);
        assert_eq!(header(&short).unwrap().frames, frames.len() - 5);
        // a chunk of odd length before the format: it and its padding byte are passed over
        let mut padded = good[..12].to_vec();
        padded.extend(b"LIST");
        padded.extend(3u32.to_le_bytes());
        padded.extend([1, 2, 3, 0]);
        padded.extend(&good[12..]);
        assert_eq!(decode(&padded, 16_000, 30.0), decode(&good, 16_000, 30.0));
    }

    #[test]
    fn length_is_judged_from_the_header() {
        let second = encode(1, 16, 8_000, &tone(440.0, 8_000, 1.0), false);
        assert_eq!(decode(&second, 16_000, 0.5), Err(Fault::TooLong));
        assert_eq!(decode(&second, 16_000, 1.0).unwrap().len(), 16_000);
        // 0.01 s more is let through
        let over = encode(1, 16, 16_000, &tone(440.0, 16_000, 1.005), false);
        assert!(decode(&over, 16_000, 1.0).is_ok());
        let far = encode(1, 16, 16_000, &tone(440.0, 16_000, 1.02), false);
        assert_eq!(decode(&far, 16_000, 1.0), Err(Fault::TooLong));
        assert_eq!(resampled_count(441, 44_100, 16_000), 160);
        assert_eq!(resampled_count(442, 44_100, 16_000), 161);
        assert_eq!(resampled_count(7, 16_000, 16_000), 7);
    }

    /// A sine is a sine of the same pitch and size at the new rate (the ends, where the filter
    /// reaches outside the sound, are not compared).
    #[test]
    fn a_tone_keeps_its_pitch_and_size_through_resampling() {
        for rate in [8_000u32, 11_025, 22_050, 24_000, 44_100, 48_000] {
            let frames = tone(440.0, rate, 0.5);
            let input: Vec<f32> = frames.iter().map(|frame| frame[0] as f32).collect();
            let output = resample(&input, rate as usize, 16_000);
            assert_eq!(output.len(), resampled_count(input.len(), rate as usize, 16_000));
            let mut worst = 0.0f64;
            for (n, &sample) in output.iter().enumerate().skip(400).take(output.len().saturating_sub(800)) {
                let expected = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * n as f64 / 16_000.0).sin();
                worst = worst.max((f64::from(sample) - expected).abs());
            }
            assert!(worst < 2e-4, "{rate}: {worst}");
        }
        // what is above half the target rate is filtered out
        let high: Vec<f32> = tone(12_000.0, 48_000, 0.2).iter().map(|frame| frame[0] as f32).collect();
        let quiet = resample(&high, 48_000, 16_000);
        assert!(quiet.iter().skip(400).take(quiet.len() - 800).all(|sample| sample.abs() < 1e-3));
        // a sound that does not change stays as it is, at its ends too
        let flat = resample(&[0.25; 2_000], 44_100, 16_000);
        assert!(flat.iter().all(|sample| (sample - 0.25).abs() < 1e-5));
        assert!(resample(&[], 44_100, 16_000).is_empty());
    }
}
