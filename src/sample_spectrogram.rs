//! Background sampler that feeds the pulse [`Pipeline`] at a fixed rate.

use crate::pulse::{Pipeline, Reading, SAMPLING_RATE_HZ};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Samples the latest skin color at [`SAMPLING_RATE_HZ`] on a background thread.
///
/// The camera thread and the sampler run on different clocks. The sampler
/// holds the latest color until a new color arrives.
pub struct SampleSpectrogram {
    /// State that the caller and the sampler thread share.
    shared: Arc<Shared>,
    /// Bins of the spectrum column that are in the pulse band.
    band: Range<usize>,
}

/// State that the caller and the sampler thread share.
struct Shared {
    /// Latest skin color as linear RGB from 0 to 1.
    sample: Mutex<[f64; 3]>,
    /// Linear magnitude of the latest spectrum, one value per bin.
    column: Mutex<Vec<f64>>,
    /// Reading after the latest spectrum.
    reading: Mutex<Reading>,
    /// Display level of the latest pulse sample, from -1 to 1.
    pulse_level: Mutex<f64>,
    /// Display levels of the last [`TRACE_LEN`] pulse samples, oldest first.
    trace: Mutex<VecDeque<f64>>,
}

/// Number of pulse samples in the trace: 10 s at [`SAMPLING_RATE_HZ`].
const TRACE_LEN: usize = 300;

impl SampleSpectrogram {
    /// Starts the sampler thread.
    pub fn new() -> Self {
        let pipeline = Pipeline::new();
        let band = pipeline.band();
        let shared = Arc::new(Shared {
            sample: Mutex::new([0.0; 3]),
            column: Mutex::new(pipeline.column().to_vec()),
            reading: Mutex::new(pipeline.reading()),
            pulse_level: Mutex::new(0.0),
            trace: Mutex::new(VecDeque::with_capacity(TRACE_LEN)),
        });

        thread::spawn({
            let shared = Arc::clone(&shared);
            move || run_thread(pipeline, &shared)
        });

        Self { shared, band }
    }

    /// Sets the skin color that the sampler holds until the next call.
    pub fn sample_and_hold(&self, rgb: [f64; 3]) {
        *lock(&self.shared.sample) = rgb;
    }

    /// Copies the latest spectrum column into `column` and resizes it as necessary.
    pub fn copy_spectrogram_into(&self, column: &mut Vec<f64>) {
        column.clone_from(&lock(&self.shared.column));
    }

    /// Returns the latest heart rate reading.
    pub fn reading(&self) -> Reading {
        *lock(&self.shared.reading)
    }

    /// Returns the display level of the latest pulse sample, from -1 to 1.
    pub fn pulse_level(&self) -> f64 {
        *lock(&self.shared.pulse_level)
    }

    /// Copies the display levels of the last 10 s of pulse samples into `trace`, oldest first.
    pub fn copy_trace_into(&self, trace: &mut Vec<f64>) {
        trace.clear();
        trace.extend(lock(&self.shared.trace).iter());
    }

    /// Returns the bins of the spectrum column that are in the pulse band.
    pub fn band(&self) -> Range<usize> {
        self.band.clone()
    }
}

/// Feeds the held sample into `pipeline` at fixed deadlines and publishes the results.
///
/// Fixed deadlines keep the rate at [`SAMPLING_RATE_HZ`]. The pipeline frequencies
/// are only correct at this rate.
fn run_thread(mut pipeline: Pipeline, shared: &Shared) {
    let period = Duration::from_secs_f64(1.0 / SAMPLING_RATE_HZ);
    let mut next_tick = Instant::now();
    loop {
        next_tick += period;
        if let Some(remaining) = next_tick.checked_duration_since(Instant::now()) {
            thread::sleep(remaining);
        }

        let rgb = *lock(&shared.sample);
        let updated = pipeline.push(rgb);
        *lock(&shared.pulse_level) = pipeline.pulse_level();
        push_trace(&shared.trace, pipeline.pulse_level());
        if updated {
            let mut column = lock(&shared.column);
            column.clear();
            column.extend_from_slice(pipeline.column());
            drop(column);

            *lock(&shared.reading) = pipeline.reading();
        }
    }
}

/// Appends `level` to `trace` and drops the oldest level at [`TRACE_LEN`].
fn push_trace(trace: &Mutex<VecDeque<f64>>, level: f64) {
    let mut trace = lock(trace);
    if trace.len() == TRACE_LEN {
        trace.pop_front();
    }

    trace.push_back(level);
}

/// Locks `mutex` and also accepts a poisoned lock.
///
/// The shared values are plain data that each write replaces in full, so a
/// panic in another thread cannot leave them half written.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
