//! Beat detection in the filtered pulse signal, for experimental HRV.
//!
//! Limit: the sampler reads held camera values on its own clock. Thus each beat
//! time has an error of up to one sample period (33 ms at 30 Hz). This error is
//! as large as a typical adult RMSSD (20 to 70 ms). A synthetic pulse with a
//! constant rate gives an RMSSD of 11 to 24 ms, which is the noise floor. Use
//! the result only as an experimental value.

use super::stats;
use std::collections::VecDeque;

/// Share of the expected beat period in which a second peak counts as ripple.
const REFRACTORY_SHARE: f64 = 0.6;

/// Largest relative difference between an interval and the expected beat period.
const INTERVAL_TOLERANCE: f64 = 0.3;

/// Number of recent beat intervals that the detector keeps.
const MAX_INTERVALS: usize = 30;

/// Number of beat intervals that the detector needs before it reports RMSSD.
const MIN_INTERVALS: usize = 10;

/// Finds beats as local maxima and keeps the plausible beat-to-beat intervals.
pub struct BeatDetector {
    /// Time between two samples in seconds.
    sample_period_s: f64,
    /// Time of the next sample in seconds since the first sample.
    elapsed_s: f64,
    /// The two previous samples, oldest first.
    previous: [f64; 2],
    /// Time of the last accepted beat in seconds. `None` before the first beat.
    last_beat_s: Option<f64>,
    /// Accepted beat intervals in seconds, oldest first. At most [`MAX_INTERVALS`] values.
    intervals: VecDeque<f64>,
}

impl BeatDetector {
    /// Makes a detector for samples at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Self {
        Self {
            sample_period_s: 1.0 / sample_rate_hz,
            elapsed_s: 0.0,
            previous: [0.0; 2],
            last_beat_s: None,
            intervals: VecDeque::with_capacity(MAX_INTERVALS),
        }
    }

    /// Adds one filtered pulse sample.
    ///
    /// `bpm` is the current heart rate estimate. Without it, the detector cannot
    /// check intervals and forgets the intervals that it has.
    pub fn push(&mut self, sample: f64, bpm: Option<f64>) {
        let [before, candidate] = self.previous;
        if let Some(offset) = local_peak_offset(before, candidate, sample) {
            let beat_s = self.elapsed_s + (offset - 1.0) * self.sample_period_s;
            self.on_beat(beat_s, bpm);
        }

        self.previous = [candidate, sample];
        self.elapsed_s += self.sample_period_s;
    }

    /// Returns the RMSSD of the kept intervals in milliseconds, or `None` with too few intervals.
    ///
    /// The detector drops implausible intervals. Two successive kept intervals
    /// can thus have a gap between them.
    pub fn rmssd_ms(&self) -> Option<f64> {
        if self.intervals.len() < MIN_INTERVALS {
            return None;
        }

        let squared_differences: Vec<f64> = self
            .intervals
            .iter()
            .zip(self.intervals.iter().skip(1))
            .map(|(a, b)| (b - a).powi(2))
            .collect();

        Some(stats::mean(&squared_differences).sqrt() * 1000.0)
    }

    /// Accepts or rejects a beat at `beat_s` and keeps its interval if it is plausible.
    fn on_beat(&mut self, beat_s: f64, bpm: Option<f64>) {
        let Some(period_s) = bpm.filter(|b| *b > 0.0).map(|b| 60.0 / b) else {
            self.intervals.clear();
            self.last_beat_s = Some(beat_s);
            return;
        };

        if let Some(last_s) = self.last_beat_s {
            let interval_s = beat_s - last_s;
            if interval_s < REFRACTORY_SHARE * period_s {
                return;
            }

            if (interval_s - period_s).abs() <= INTERVAL_TOLERANCE * period_s {
                self.record(interval_s);
            }
        }

        self.last_beat_s = Some(beat_s);
    }

    /// Stores an interval and drops the oldest one at capacity.
    fn record(&mut self, interval_s: f64) {
        if self.intervals.len() == MAX_INTERVALS {
            self.intervals.pop_front();
        }

        self.intervals.push_back(interval_s);
    }
}

/// Returns the sub-sample offset of a peak at `candidate`, or `None` if it is no peak.
///
/// The offset is the vertex of a parabola through the three samples, from -0.5 to 0.5.
fn local_peak_offset(before: f64, candidate: f64, after: f64) -> Option<f64> {
    if !(before < candidate && candidate >= after && candidate > 0.0) {
        return None;
    }

    let denominator = before - 2.0 * candidate + after;
    if denominator.abs() <= f64::EPSILON {
        return Some(0.0);
    }

    Some((0.5 * (before - after) / denominator).clamp(-0.5, 0.5))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn steady_sine_has_low_rmssd() {
        let sample_rate_hz = 30.0;
        let bpm = 72.0;
        let mut detector = BeatDetector::new(sample_rate_hz);
        for n in 0..(30 * 30) {
            let t = f64::from(n) / sample_rate_hz;
            detector.push((2.0 * PI * bpm / 60.0 * t).sin(), Some(bpm));
        }

        let rmssd = detector
            .rmssd_ms()
            .expect("30 s of beats give enough intervals");
        assert!(
            rmssd < 5.0,
            "a steady sine has almost no variability, got {rmssd} ms"
        );
    }
}
