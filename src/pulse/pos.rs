//! Plane-orthogonal-to-skin (POS) pulse extraction.
//!
//! The method is from Wang et al., "Algorithmic Principles of Remote PPG",
//! IEEE TBME 64(7), 2017. It projects the normalized RGB signal onto a plane
//! that cancels changes in light intensity. The pulse changes the color of the
//! skin, so it stays in the projection.

use super::stats;
use std::collections::VecDeque;

/// Smallest channel mean that the projection accepts.
///
/// A darker window, for example the zero input before a face is found, gives zero output.
const MIN_CHANNEL_MEAN: f64 = 1e-6;

/// Streaming POS projection with overlap-add of the window projections.
pub struct Pos {
    /// Window length in samples. Always at least 1.
    len: usize,
    /// The last `len` RGB samples, oldest first.
    window: VecDeque<[f64; 3]>,
    /// Overlap-add sums, aligned with `window`. Always holds `len` values.
    overlap: VecDeque<f64>,
}

impl Pos {
    /// Makes a projection with a window of `len` samples.
    ///
    /// # Panics
    ///
    /// Panics if `len` is 0.
    pub fn new(len: usize) -> Self {
        assert!(len > 0, "the POS window length must be more than 0");

        Self {
            len,
            window: VecDeque::with_capacity(len),
            overlap: std::iter::repeat_n(0.0, len).collect(),
        }
    }

    /// Adds one RGB sample and returns one pulse sample.
    ///
    /// The output lags the input by `len - 1` samples. Returns `None` until the
    /// first window is full.
    pub fn push(&mut self, rgb: [f64; 3]) -> Option<f64> {
        if self.window.len() == self.len {
            self.window.pop_front();
        }

        self.window.push_back(rgb);
        if self.window.len() < self.len {
            return None;
        }

        let projection = self.project();
        for (sum, value) in self.overlap.iter_mut().zip(projection) {
            *sum += value;
        }

        let output = self
            .overlap
            .pop_front()
            .expect("overlap holds len values: push_back follows each pop_front");
        self.overlap.push_back(0.0);

        Some(output)
    }

    /// Projects the current window onto the POS plane and removes the mean.
    fn project(&self) -> Vec<f64> {
        let Some(means) = channel_means(&self.window) else {
            return vec![0.0; self.len];
        };

        let (s1, s2): (Vec<f64>, Vec<f64>) = self
            .window
            .iter()
            .map(|&[r, g, b]| {
                let (r, g, b) = (r / means[0], g / means[1], b / means[2]);
                (g - b, g + b - 2.0 * r)
            })
            .unzip();

        let s2_spread = stats::std_dev(&s2);
        let alpha = if s2_spread > f64::EPSILON {
            stats::std_dev(&s1) / s2_spread
        } else {
            0.0
        };

        let combined: Vec<f64> = s1.iter().zip(&s2).map(|(a, b)| a + alpha * b).collect();
        let center = stats::mean(&combined);

        combined.iter().map(|v| v - center).collect()
    }
}

/// Returns the mean of each channel, or `None` if a mean is too small or not finite.
fn channel_means(window: &VecDeque<[f64; 3]>) -> Option<[f64; 3]> {
    let mut sums = [0.0; 3];
    for sample in window {
        for (sum, value) in sums.iter_mut().zip(sample) {
            *sum += value;
        }
    }

    let count = stats::count_as_f64(window.len());
    let means = sums.map(|sum| sum / count);

    means
        .iter()
        .all(|m| m.is_finite() && *m > MIN_CHANNEL_MEAN)
        .then_some(means)
}
