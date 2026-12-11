//! Pulse extraction and heart rate estimation from skin color samples.
//!
//! [`Pipeline`] holds no clock and no locks. It takes one RGB sample per tick
//! at [`SAMPLING_RATE_HZ`] and sends each sample through these steps:
//!
//! ```mermaid
//! flowchart LR
//!     rgb[RGB sample] --> pos[POS projection]
//!     pos --> bandpass[Band-pass 0.7 to 4 Hz]
//!     bandpass --> stft[STFT]
//!     bandpass --> beats[Beat detector]
//!     stft --> peak[Spectral peak]
//!     peak --> tracker[BPM tracker]
//!     tracker --> reading[Reading]
//!     beats --> reading
//! ```
//!
//! The first heart rate is available after approximately 14 s: 1.6 s for the
//! POS window, 10 s for the STFT frame and 2 s for the tracker median.

mod beats;
mod filter;
mod level;
mod peak;
mod pos;
mod stats;
mod tracker;

use beats::BeatDetector;
use filter::Bandpass;
use level::Level;
use peak::Peak;
use pos::Pos;
use ruststft::{Complex, Stft, Window};
use std::ops::Range;
use tracker::BpmTracker;

/// Rate in hertz at which the pipeline expects its samples.
pub const SAMPLING_RATE_HZ: f64 = 30.0;

/// Lowest pulse frequency in hertz that the pipeline accepts (42 BPM).
const MIN_PULSE_HZ: f64 = 0.7;

/// Highest pulse frequency in hertz that the pipeline accepts (240 BPM).
const MAX_PULSE_HZ: f64 = 4.0;

/// Number of samples in one STFT frame (10 s at [`SAMPLING_RATE_HZ`]).
const STFT_FRAME_LEN: usize = 300;

/// Number of samples between two STFT frames (1 s at [`SAMPLING_RATE_HZ`]).
const STFT_HOP: usize = 30;

/// Number of samples in one POS window (1.6 s at [`SAMPLING_RATE_HZ`]).
const POS_WINDOW_LEN: usize = 48;

/// Returns the center frequency of spectrum bin `bin` in beats per minute.
///
/// The bins of [`Pipeline::column`] are 0.1 Hz (6 BPM) apart.
#[must_use]
pub fn bin_bpm(bin: usize) -> f64 {
    stats::count_as_f64(bin) * SAMPLING_RATE_HZ * 60.0 / stats::count_as_f64(STFT_FRAME_LEN)
}

/// Lowest peak confidence at which the reading includes HRV.
const HRV_MIN_CONFIDENCE: f64 = 0.6;

/// The latest heart rate estimate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Reading {
    /// Smoothed heart rate in beats per minute.
    ///
    /// `None` until the tracker has enough confident spectra.
    pub bpm: Option<f64>,
    /// Peak frequency of the latest spectrum in beats per minute, also when its confidence is low.
    ///
    /// Compare it with a real pulse to tune the confidence threshold.
    pub peak_bpm: Option<f64>,
    /// Peak confidence of the latest spectrum, from 0 to 1.
    pub confidence: f64,
    /// Experimental RMSSD in milliseconds.
    ///
    /// `None` unless the heart rate is known, the latest peak is confident and
    /// the detector has enough beat intervals.
    pub rmssd_ms: Option<f64>,
}

/// Converts RGB skin samples to a pulse spectrum and a heart rate reading.
pub struct Pipeline {
    /// Removes intensity changes from the RGB samples.
    pos: Pos,
    /// Keeps only the pulse band of the POS output.
    bandpass: Bandpass,
    /// Computes one spectrum per [`STFT_HOP`] samples.
    stft: Stft<f64>,
    /// Output buffer for the STFT. Holds `stft.n_freqs()` values.
    spectrum: Vec<Complex<f64>>,
    /// Linear magnitude of the latest spectrum. Holds `stft.n_freqs()` values.
    column: Vec<f64>,
    /// Center frequency in hertz of each bin in `column`.
    freqs: Vec<f64>,
    /// Bins of `column` that are in the pulse band.
    band: Range<usize>,
    /// Smooths the heart rate over the latest spectra.
    tracker: BpmTracker,
    /// Finds single beats for HRV.
    beats: BeatDetector,
    /// Scales the filtered pulse to a display level.
    level: Level,
    /// Display level of the latest filtered pulse sample, from -1 to 1.
    pulse_level: f64,
    /// The reading after the latest spectrum.
    reading: Reading,
}

impl Pipeline {
    /// Makes an empty pipeline.
    ///
    /// # Panics
    ///
    /// Panics only if the constant STFT configuration is not valid.
    #[must_use]
    pub fn new() -> Self {
        let stft = Stft::builder()
            .window(Window::hann(STFT_FRAME_LEN))
            .hop_size(STFT_HOP)
            .build()
            .expect("the STFT configuration is constant and valid");
        let freqs = stft.freqs(SAMPLING_RATE_HZ);
        let band = band_bins(&freqs);
        let n_freqs = stft.n_freqs();

        Self {
            pos: Pos::new(POS_WINDOW_LEN),
            bandpass: Bandpass::new(MIN_PULSE_HZ, MAX_PULSE_HZ, SAMPLING_RATE_HZ),
            stft,
            spectrum: vec![Complex::default(); n_freqs],
            column: vec![0.0; n_freqs],
            freqs,
            band,
            tracker: BpmTracker::default(),
            beats: BeatDetector::new(SAMPLING_RATE_HZ),
            level: Level::new(SAMPLING_RATE_HZ),
            pulse_level: 0.0,
            reading: Reading::default(),
        }
    }

    /// Adds one RGB sample and updates the spectrum and the reading.
    ///
    /// The channel values are linear intensities, for example from 0 to 1.
    /// Returns `true` when a new spectrum is available.
    pub fn push(&mut self, rgb: [f64; 3]) -> bool {
        let Some(pulse) = self.pos.push(rgb) else {
            return false;
        };

        let filtered = self.bandpass.process(pulse);
        self.pulse_level = self.level.push(filtered);
        self.beats.push(filtered, self.tracker.bpm());
        self.stft.append(&[filtered]);

        let mut updated = false;
        while self.stft.ready() {
            self.analyze_frame();
            updated = true;
        }

        updated
    }

    /// Returns the linear magnitude of the latest spectrum, one value per bin.
    #[must_use]
    pub fn column(&self) -> &[f64] {
        &self.column
    }

    /// Returns the bins of [`Pipeline::column`] that are in the pulse band.
    #[must_use]
    pub fn band(&self) -> Range<usize> {
        self.band.clone()
    }

    /// Returns the display level of the latest pulse sample, from -1 to 1.
    ///
    /// The level is scaled to the recent pulse strength. It lags the real
    /// pulse by the POS window of 1.6 s.
    #[must_use]
    pub fn pulse_level(&self) -> f64 {
        self.pulse_level
    }

    /// Returns the reading after the latest spectrum.
    #[must_use]
    pub fn reading(&self) -> Reading {
        self.reading
    }

    /// Computes the spectrum of the ready STFT frame and updates the reading.
    fn analyze_frame(&mut self) {
        self.stft
            .process_into(&mut self.spectrum)
            .expect("the spectrum holds n_freqs values and a frame is ready");
        self.stft.step();

        for (magnitude, bin) in self.column.iter_mut().zip(&self.spectrum) {
            *magnitude = bin.norm();
        }

        let peak = peak::find(&self.column, &self.freqs, self.band());
        self.tracker.push(peak);
        self.reading = self.make_reading(peak);
    }

    /// Combines the tracker, the latest peak and the beat detector into a reading.
    fn make_reading(&self, peak: Option<Peak>) -> Reading {
        let bpm = self.tracker.bpm();
        let peak_bpm = peak.map(|p| p.frequency_hz * 60.0);
        let confidence = peak.map_or(0.0, |p| p.confidence);
        let rmssd_ms = if bpm.is_some() && confidence >= HRV_MIN_CONFIDENCE {
            self.beats.rmssd_ms()
        } else {
            None
        };

        Reading {
            bpm,
            peak_bpm,
            confidence,
            rmssd_ms,
        }
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the bins with a frequency from [`MIN_PULSE_HZ`] to [`MAX_PULSE_HZ`].
fn band_bins(freqs: &[f64]) -> Range<usize> {
    let start = freqs
        .iter()
        .position(|&f| f >= MIN_PULSE_HZ)
        .expect("the Nyquist frequency is above MIN_PULSE_HZ");
    let end = freqs
        .iter()
        .position(|&f| f > MAX_PULSE_HZ)
        .unwrap_or(freqs.len());

    start..end
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Skin color of the synthetic face, as linear RGB from 0 to 1.
    const SKIN: [f64; 3] = [0.55, 0.45, 0.40];

    /// Relative pulse amplitude of each channel. The pulse is strongest in green.
    const PULSE_WEIGHTS: [f64; 3] = [0.3, 1.0, 0.2];

    /// Small deterministic noise source (64-bit linear congruential generator).
    struct Noise(u64);

    impl Noise {
        /// Returns a value from -0.5 to 0.5.
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);

            f64::from(u32::try_from(self.0 >> 40).expect("24 bits fit in u32"))
                / f64::from(1_u32 << 24)
                - 0.5
        }
    }

    /// Makes the RGB sample at time `t_s` of a face with a pulse at `bpm`.
    ///
    /// The pulse has a 2nd and a 3rd harmonic, like the sharp upstroke of a real
    /// pulse wave. Its base amplitude is 0.3 % of the skin color. A light flicker with
    /// 5 % amplitude, partly inside the pulse band, changes all channels equally.
    fn face_sample(t_s: f64, bpm: Option<f64>, noise: &mut Noise) -> [f64; 3] {
        let pulse = bpm.map_or(0.0, |bpm| {
            let phase = 2.0 * PI * bpm / 60.0 * t_s;
            0.003 * (phase.sin() + 0.5 * (2.0 * phase).sin() + 0.25 * (3.0 * phase).sin())
        });
        let light = 1.0 + 0.04 * (2.0 * PI * 0.2 * t_s).sin() + 0.01 * (2.0 * PI * 2.7 * t_s).sin();

        let mut rgb = [0.0; 3];
        for ((value, skin), weight) in rgb.iter_mut().zip(SKIN).zip(PULSE_WEIGHTS) {
            *value = skin * light * (1.0 + weight * pulse) + 0.0005 * noise.next();
        }

        rgb
    }

    /// Runs `seconds` of synthetic face samples and returns the final reading.
    fn run(seconds: u32, bpm: Option<f64>) -> Reading {
        let mut pipeline = Pipeline::new();
        let mut noise = Noise(42);
        for n in 0..(seconds * 30) {
            let t_s = f64::from(n) / SAMPLING_RATE_HZ;
            pipeline.push(face_sample(t_s, bpm, &mut noise));
        }

        pipeline.reading()
    }

    #[test]
    fn finds_pulse_under_light_flicker() {
        let reading = run(40, Some(72.0));
        let bpm = reading
            .bpm
            .expect("40 s of a clear pulse give a heart rate");

        assert!((bpm - 72.0).abs() <= 2.0, "expected 72 BPM, got {bpm}");
        assert!(reading.confidence >= tracker::MIN_CONFIDENCE, "{reading:?}");
    }

    #[test]
    fn reports_no_pulse_without_pulse() {
        let reading = run(40, None);

        assert_eq!(reading.bpm, None, "{reading:?}");
    }

    #[test]
    fn zero_input_gives_no_nan() {
        let mut pipeline = Pipeline::new();
        for _ in 0..(20 * 30) {
            pipeline.push([0.0; 3]);
        }

        assert!(pipeline.column().iter().all(|m| m.is_finite()));
        assert_eq!(pipeline.reading().bpm, None);
        assert!(pipeline.reading().confidence.is_finite());
    }
}
