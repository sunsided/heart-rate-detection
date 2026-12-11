use ruststft::{Complex, Stft, Window};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub struct SampleSpectrogram {
    spectrogram_column: Arc<Mutex<Vec<f64>>>,
    sample: Arc<Mutex<f64>>,
    freqs: Vec<f64>,
}

impl SampleSpectrogram {
    const STFT_WINDOW_SIZE: usize = 300;
    const STFT_STEP_SIZE: usize = 30;
    const SAMPLING_RATE: usize = 30;

    pub fn new() -> Self {
        let stft = Stft::builder()
            .window(Window::hann(Self::STFT_WINDOW_SIZE))
            .hop_size(Self::STFT_STEP_SIZE)
            .build()
            .expect("valid STFT configuration");
        let freqs = stft.freqs(Self::SAMPLING_RATE as _);

        let sample = Arc::new(Mutex::new(0.0));

        let spectrogram_column: Vec<f64> = std::iter::repeat(0.).take(stft.n_freqs()).collect();

        let spectrogram_column = Arc::new(Mutex::new(spectrogram_column));

        thread::spawn({
            let sample = sample.clone();
            let spectrogram_column = spectrogram_column.clone();
            move || Self::run_thread(stft, sample, spectrogram_column)
        });

        Self {
            spectrogram_column,
            sample,
            freqs,
        }
    }

    pub fn sample_and_hold(&self, sample: f64) {
        let mut value = self.sample.lock().unwrap();
        *value = sample;
    }

    pub fn copy_spectrogram_into(&self, column: &mut Vec<f64>) {
        let spectrogram = self.spectrogram_column.lock().unwrap();
        if column.len() != spectrogram.len() {
            column.resize(spectrogram.len(), 0.0);
        }

        column.copy_from_slice(&spectrogram);
    }

    /// Determines the corresponding frequencies of a column of the spectrogram.
    pub fn frequencies(&self) -> &Vec<f64> {
        &self.freqs
    }

    fn run_thread(
        mut stft: Stft<f64>,
        sample: Arc<Mutex<f64>>,
        spectrogram_column: Arc<Mutex<Vec<f64>>>,
    ) {
        let mut buffer: Vec<Complex<f64>> = vec![Complex::default(); stft.n_freqs()];

        // pre-fill
        stft.append(&vec![0.0; Self::STFT_WINDOW_SIZE]);

        let mut samples = [0.0];
        let sample_delay = Duration::from_secs_f64(1.0 / (Self::SAMPLING_RATE as f64));

        let mut last_tick = Instant::now();
        loop {
            // Sample every ~30 Hz
            let now = Instant::now();
            let delay = now - last_tick;
            if delay < sample_delay {
                let remaining = sample_delay - delay;
                thread::sleep(remaining);
            }

            last_tick = now;

            let sample = sample.lock().unwrap();
            samples[0] = *sample;
            stft.append(&samples);

            while stft.ready() {
                stft.process_into(&mut buffer[..])
                    .expect("buffer matches n_freqs and a frame is ready");
                stft.step();

                /*
                // Normalize the spectrum.
                let length_adjustment = 1.0 / (buffer.len() as f64);
                let amplitude_adjustment = 1.0 / 1.0;
                for value in &mut buffer {
                    *value = (10.0_f64.powf(*value) * length_adjustment * amplitude_adjustment);
                }
                */

                // Copy the data over.
                // Log-magnitude clamped at zero, as ruststft 0.3's `compute_column` did.
                let mut spectrogram_column = spectrogram_column.lock().unwrap();
                for (dst, src) in spectrogram_column.iter_mut().zip(&buffer) {
                    *dst = src.norm().log10().max(0.0);
                }
            }
        }
    }
}
