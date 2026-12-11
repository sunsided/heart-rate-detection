//! Second-order IIR filters, designed with the RBJ audio EQ cookbook formulas.

use std::f64::consts::{PI, SQRT_2};

/// Butterworth band-pass filter: a high-pass biquad followed by a low-pass biquad.
pub struct Bandpass {
    /// Removes slow drift below the lower cutoff.
    high: Biquad,
    /// Removes noise above the upper cutoff.
    low: Biquad,
}

impl Bandpass {
    /// Makes a band-pass filter that passes `low_cut_hz` to `high_cut_hz`.
    ///
    /// Both cutoffs must be above 0 and below half of `sample_rate_hz`.
    pub fn new(low_cut_hz: f64, high_cut_hz: f64, sample_rate_hz: f64) -> Self {
        Self {
            high: Biquad::high_pass(low_cut_hz, sample_rate_hz),
            low: Biquad::low_pass(high_cut_hz, sample_rate_hz),
        }
    }

    /// Filters one sample and returns the output sample.
    pub fn process(&mut self, sample: f64) -> f64 {
        self.low.process(self.high.process(sample))
    }
}

/// One second-order IIR section in direct form I with Q = 1/sqrt(2).
struct Biquad {
    /// Feed-forward coefficients b0, b1, b2, normalized by a0.
    b: [f64; 3],
    /// Feedback coefficients a1, a2, normalized by a0.
    a: [f64; 2],
    /// The last two inputs, newest first.
    x: [f64; 2],
    /// The last two outputs, newest first.
    y: [f64; 2],
}

impl Biquad {
    /// Makes a low-pass section with the cutoff `cutoff_hz`.
    fn low_pass(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let (cos, alpha) = Self::angle_terms(cutoff_hz, sample_rate_hz);
        let edge = f64::midpoint(1.0, -cos);

        Self::normalized(
            [edge, 1.0 - cos, edge],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    /// Makes a high-pass section with the cutoff `cutoff_hz`.
    fn high_pass(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let (cos, alpha) = Self::angle_terms(cutoff_hz, sample_rate_hz);
        let edge = f64::midpoint(1.0, cos);

        Self::normalized(
            [edge, -(1.0 + cos), edge],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    /// Returns `cos(w0)` and `alpha = sin(w0) / (2 Q)` for the cutoff frequency.
    fn angle_terms(cutoff_hz: f64, sample_rate_hz: f64) -> (f64, f64) {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate_hz;

        // With Q = 1/sqrt(2), the term 2 Q is sqrt(2).
        (w0.cos(), w0.sin() / SQRT_2)
    }

    /// Divides all coefficients by `a[0]` and starts with zero state.
    fn normalized(b: [f64; 3], a: [f64; 3]) -> Self {
        let [a0, a1, a2] = a;

        Self {
            b: b.map(|v| v / a0),
            a: [a1 / a0, a2 / a0],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    /// Filters one sample and returns the output sample.
    fn process(&mut self, input: f64) -> f64 {
        let [b0, b1, b2] = self.b;
        let [a1, a2] = self.a;
        let [x1, x2] = self.x;
        let [y1, y2] = self.y;
        let output = b0 * input + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;

        self.x = [input, x1];
        self.y = [output, y1];

        output
    }
}
