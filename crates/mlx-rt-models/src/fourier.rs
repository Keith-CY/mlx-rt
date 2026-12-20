//! The discrete Fourier transform the sound features of the models are made with, on the host in
//! double precision.

/// A complex number in double precision.
#[derive(Clone, Copy, Default)]
pub(crate) struct Complex {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl Complex {
    fn mul(self, other: Complex) -> Complex {
        Complex { re: self.re * other.re - self.im * other.im, im: self.re * other.im + self.im * other.re }
    }
}

/// The discrete Fourier transform of a fixed length, any length: the length is taken apart
/// into its prime factors and the transform into smaller ones, one factor at a time.
pub(crate) struct Fourier {
    length: usize,
    /// Smallest last: the first split is by the largest factor
    factors: Vec<usize>,
    /// `exp(-2 pi i k / length)` for every `k`
    turns: Vec<Complex>,
}

impl Fourier {
    pub(crate) fn new(length: usize) -> Fourier {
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
    pub(crate) fn forward(&self, input: &[f64], out: &mut [Complex]) {
        self.work(input, 0, 1, &self.factors, out);
    }
}
