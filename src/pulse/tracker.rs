//! Smoothing of the heart rate estimates from consecutive spectra.

use super::peak::Peak;
use std::collections::VecDeque;

/// Lowest peak confidence that the tracker accepts as a heart rate estimate.
///
/// In synthetic tests, white noise without a pulse peaks at 0.44. A clear pulse
/// with harmonics gives 0.67 to 0.81, because the harmonics are outside the
/// peak lobe. These values come only from synthetic data. Tune this value with
/// the confidence on the screen.
pub const MIN_CONFIDENCE: f64 = 0.5;

/// Number of recent estimates that the median uses.
const CAPACITY: usize = 5;

/// Number of estimates that the tracker needs before it reports a heart rate.
const MIN_ESTIMATES: usize = 3;

/// Number of rejected spectra in a row after which the tracker forgets its estimates.
const MAX_MISSES: usize = 5;

/// Median filter over the recent confident heart rate estimates.
#[derive(Debug, Default)]
pub struct BpmTracker {
    /// Accepted estimates in beats per minute, oldest first. At most [`CAPACITY`] values.
    recent: VecDeque<f64>,
    /// Number of rejected spectra since the last accepted estimate.
    misses: usize,
}

impl BpmTracker {
    /// Adds the peak of a new spectrum. A missing or weak peak counts as a miss.
    pub fn push(&mut self, peak: Option<Peak>) {
        match peak {
            Some(peak) if peak.confidence >= MIN_CONFIDENCE => {
                self.accept(peak.frequency_hz * 60.0);
            }
            _ => self.miss(),
        }
    }

    /// Returns the median heart rate in beats per minute, or `None` with too few estimates.
    pub fn bpm(&self) -> Option<f64> {
        if self.recent.len() < MIN_ESTIMATES {
            return None;
        }

        median(&self.recent)
    }

    /// Stores an accepted estimate and drops the oldest one at capacity.
    fn accept(&mut self, bpm: f64) {
        if self.recent.len() == CAPACITY {
            self.recent.pop_front();
        }

        self.recent.push_back(bpm);
        self.misses = 0;
    }

    /// Counts a rejected spectrum and forgets all estimates after too many in a row.
    fn miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
        if self.misses >= MAX_MISSES {
            self.recent.clear();
        }
    }
}

/// Returns the median of `values`, or `None` for no values.
fn median(values: &VecDeque<f64>) -> Option<f64> {
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);

    let mid = sorted.len() / 2;
    let upper = *sorted.get(mid)?;
    if sorted.len() % 2 == 1 {
        return Some(upper);
    }

    let lower = *sorted.get(mid.checked_sub(1)?)?;

    Some(f64::midpoint(lower, upper))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Makes a peak at `bpm` beats per minute with full confidence.
    fn confident(bpm: f64) -> Peak {
        Peak {
            frequency_hz: bpm / 60.0,
            confidence: 1.0,
        }
    }

    #[test]
    fn reports_median_after_enough_estimates() {
        let mut tracker = BpmTracker::default();
        tracker.push(Some(confident(70.0)));
        tracker.push(Some(confident(90.0)));
        assert_eq!(tracker.bpm(), None);

        tracker.push(Some(confident(72.0)));
        let bpm = tracker.bpm().expect("three estimates are enough");
        assert!((bpm - 72.0).abs() < 1e-9, "median is 72, got {bpm}");
    }

    #[test]
    fn forgets_estimates_after_many_misses() {
        let mut tracker = BpmTracker::default();
        for _ in 0..MIN_ESTIMATES {
            tracker.push(Some(confident(72.0)));
        }

        for _ in 0..MAX_MISSES {
            tracker.push(None);
        }

        assert_eq!(tracker.bpm(), None);
    }
}
