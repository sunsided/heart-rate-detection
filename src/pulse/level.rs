//! Scaling of the filtered pulse signal to a display level.

/// Time constant in seconds over which the level follows the signal strength.
const TIME_CONSTANT_S: f64 = 3.0;

/// Smallest mean square that counts as a signal. Weaker input gives level 0.
const MIN_MEAN_SQUARE: f64 = 1e-18;

/// Signal value in RMS units that gives the full level of 1.
///
/// A sine has its peaks at 1.41 RMS, so most beats almost reach full level.
const FULL_SCALE_RMS: f64 = 1.5;

/// Scales the pulse signal by its recent RMS, so the level does not depend on light or skin.
pub struct Level {
    /// Weight of a new sample in the mean square, from 0 to 1.
    alpha: f64,
    /// Exponential moving mean of the squared signal.
    mean_square: f64,
}

impl Level {
    /// Makes a level for samples at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Self {
        Self {
            alpha: 1.0 / (TIME_CONSTANT_S * sample_rate_hz),
            mean_square: 0.0,
        }
    }

    /// Adds one filtered pulse sample and returns its level from -1 to 1.
    ///
    /// The result is 0 for a non-finite sample or a signal without energy.
    pub fn push(&mut self, sample: f64) -> f64 {
        if !sample.is_finite() {
            return 0.0;
        }

        self.mean_square += self.alpha * (sample * sample - self.mean_square);
        if self.mean_square < MIN_MEAN_SQUARE {
            return 0.0;
        }

        (sample / (FULL_SCALE_RMS * self.mean_square.sqrt())).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn scales_weak_and_strong_signals_alike() {
        for amplitude in [1e-4, 1.0] {
            let mut level = Level::new(30.0);
            let mut peak: f64 = 0.0;
            for n in 0..(30 * 20) {
                let value = level.push(amplitude * (2.0 * PI * 1.2 * f64::from(n) / 30.0).sin());
                if n >= 30 * 10 {
                    peak = peak.max(value);
                }
            }

            assert!(
                (0.8..=1.0).contains(&peak),
                "amplitude {amplitude} gives peak {peak}"
            );
        }
    }

    #[test]
    fn gives_zero_without_signal() {
        let mut level = Level::new(30.0);

        assert!(level.push(0.0).abs() < f64::EPSILON);
        assert!(level.push(f64::NAN).abs() < f64::EPSILON);
    }
}
