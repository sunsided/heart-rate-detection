//! The per-frame work on a background thread: face tracking, skin sampling and the pulse pipeline.
//!
//! The work runs at the camera frame rate, also while the window is hidden.
//! The UI only reads the latest [`Snapshot`].

use crate::camera::{CameraCapture, FrameNotification};
use crate::face_detector::FaceDetector;
use crate::face_tracker::{FacePose, FaceTracker};
use crate::frame::Frame;
use crate::geometry::Rect;
use crate::pulse::Reading;
use crate::recorder::Recorder;
use crate::sample_spectrogram::SampleSpectrogram;
use crate::skin;
use std::ops::Range;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;

/// Everything the UI shows for one camera frame.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Number of the camera frame, from 0. A new number means a new frame.
    pub number: u64,
    /// The camera frame.
    pub frame: Arc<Frame>,
    /// Capture rate in frames per second over the last second.
    pub fps: f32,
    /// The tracked face, or `None` while no face is known.
    pub face: Option<FacePose>,
    /// `true` if the latest detection run found the face.
    pub fresh: bool,
    /// The skin regions that the pulse pipeline sampled, in frame pixels.
    pub skin: Vec<Rect>,
    /// The latest heart rate estimate.
    pub reading: Reading,
    /// Display level of the latest pulse sample, from -1 to 1.
    pub pulse_level: f64,
    /// Display levels of the last 10 s of pulse samples, oldest first.
    pub trace: Vec<f64>,
    /// Magnitudes of the latest spectrum in the pulse band, lowest frequency first.
    pub spectrum: Vec<f64>,
    /// Spectrum bins of the pulse band. `spectrum[0]` is bin `band.start`.
    pub band: Range<usize>,
}

/// The latest snapshot, shared between the worker and the UI. `None` before the first frame.
pub type SharedSnapshot = Arc<Mutex<Option<Snapshot>>>;

/// The parts that the worker thread owns.
pub struct Worker {
    /// The camera.
    pub camera: CameraCapture,
    /// Notifications from the camera thread, one for each new frame.
    pub notifications: Receiver<FrameNotification>,
    /// The face detector.
    pub detector: FaceDetector,
    /// The optional CSV recording of the skin color.
    pub recorder: Option<Recorder>,
}

impl Worker {
    /// Starts the worker thread. It calls `repaint` after each new snapshot.
    pub fn spawn(self, repaint: impl Fn() + Send + 'static) -> SharedSnapshot {
        let shared = SharedSnapshot::default();
        thread::spawn({
            let shared = Arc::clone(&shared);
            move || self.run(&shared, &repaint)
        });

        shared
    }

    /// Processes each camera frame until the camera stops.
    fn run(mut self, shared: &Mutex<Option<Snapshot>>, repaint: &dyn Fn()) {
        let spectrogram = SampleSpectrogram::new();
        let mut tracker = FaceTracker::new();
        let mut last_sequence = None;
        let mut last_reading = Reading::default();
        let mut number = 0_u64;

        while let Ok(FrameNotification::NewFrame { fps }) = self.notifications.recv() {
            let Some(frame) = self.camera.frame() else {
                continue;
            };

            self.detector.provide_image(&frame);

            // The tracker predicts every frame and blends in each detection once.
            let detection = self.detector.face();
            let new_detection = detection.filter(|d| Some(d.sequence) != last_sequence);
            last_sequence = detection.map(|d| d.sequence);
            let face = tracker.step(new_detection.map(|d| d.pose));

            let skin = sample_skin(&frame, face, &spectrogram, &mut self.recorder);
            let reading = spectrogram.reading();
            if reading != last_reading {
                println!("{}", reading_line(reading));
                last_reading = reading;
            }

            let snapshot = Snapshot {
                number,
                frame,
                fps,
                face,
                fresh: detection.is_some_and(|d| d.fresh),
                skin,
                reading,
                pulse_level: spectrogram.pulse_level(),
                trace: trace(&spectrogram),
                spectrum: spectrum(&spectrogram),
                band: spectrogram.band(),
            };
            *lock(shared) = Some(snapshot);
            repaint();
            number = number.wrapping_add(1);
        }
    }
}

/// Measures the mean skin color of `face` in `frame` and gives it to the pulse pipeline.
///
/// The color also goes to `recorder`, if there is one. A failed write stops the
/// recording and the program continues. Returns the skin regions.
fn sample_skin(
    frame: &Frame,
    face: Option<FacePose>,
    spectrogram: &SampleSpectrogram,
    recorder: &mut Option<Recorder>,
) -> Vec<Rect> {
    let regions = face.map_or_else(Vec::new, |face| skin::regions(face.eyes, frame.size()));
    let rgb = skin::mean_rgb(frame, &regions);
    if let Some(rgb) = rgb {
        spectrogram.sample_and_hold(rgb);
    }

    if let Some(Err(e)) = recorder.as_mut().map(|r| r.write(rgb)) {
        eprintln!("Recording stopped: {e}");
        *recorder = None;
    }

    regions
}

/// Returns the display levels of the last 10 s of pulse samples.
fn trace(spectrogram: &SampleSpectrogram) -> Vec<f64> {
    let mut trace = Vec::new();
    spectrogram.copy_trace_into(&mut trace);

    trace
}

/// Returns the latest spectrum magnitudes in the pulse band.
fn spectrum(spectrogram: &SampleSpectrogram) -> Vec<f64> {
    let mut column = Vec::new();
    spectrogram.copy_spectrogram_into(&mut column);

    column
        .get(spectrogram.band())
        .map_or_else(Vec::new, <[f64]>::to_vec)
}

/// Formats `reading` as one log line. Unknown values show as `--`.
pub fn reading_line(reading: Reading) -> String {
    let bpm = reading
        .bpm
        .map_or_else(|| "--".to_owned(), |bpm| format!("{bpm:.0}"));
    let peak = reading
        .peak_bpm
        .map_or_else(|| "--".to_owned(), |bpm| format!("{bpm:.0}"));
    let rmssd = reading
        .rmssd_ms
        .map_or_else(|| "--".to_owned(), |ms| format!("{ms:.0} ms"));

    format!(
        "BPM {bpm}  peak {peak}  conf {:.2}  RMSSD {rmssd} (experimental)",
        reading.confidence
    )
}

/// Locks `mutex` and also accepts a poisoned lock.
///
/// The snapshot is plain data that each write replaces in full.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
