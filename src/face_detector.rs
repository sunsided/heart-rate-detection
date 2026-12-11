use opencv::core::{Rect, Size, Vector};
use opencv::imgproc::{cvt_color, equalize_hist, resize, COLOR_BGR2GRAY, INTER_LINEAR};
use opencv::objdetect::CascadeClassifier;
use opencv::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Runs Haar cascade face detection on a background thread.
pub struct FaceDetector {
    /// The frame that waits for the next detection run. `None` while the thread works.
    image: Arc<Mutex<Option<Mat>>>,
    /// `true` when the thread is ready for a new frame.
    need_new: Arc<AtomicBool>,
    /// The latest detection. `None` before the first face.
    face: Arc<Mutex<Option<Detection>>>,
}

/// The latest result of the face detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Detection {
    /// Face box in full-frame pixels.
    pub rect: Rect,
    /// `true` if the latest detection run found this face.
    ///
    /// `false` if the latest run found no face, and `rect` is the previous face.
    pub fresh: bool,
    /// Number of the detection run that found `rect`.
    ///
    /// The number increases by 1 for each found face, so a changed number marks a new detection.
    pub sequence: u64,
}

impl FaceDetector {
    // Reduced-size image dimensions for face detection
    const SCALE_FACTOR: f64 = 0.5_f64;
    const SCALE_FACTOR_INV: i32 = (1f64 / Self::SCALE_FACTOR) as i32;

    // TODO: Refactor into function returning Result
    pub fn new(xml_file: &PathBuf) -> Self {
        let str = xml_file.to_str().unwrap();
        let classifier = CascadeClassifier::new(str).unwrap();
        let image = Arc::new(Mutex::new(None));
        let need_new = Arc::new(AtomicBool::new(true));
        let face = Arc::new(Mutex::new(None));

        thread::spawn({
            let image = image.clone();
            let need_new = need_new.clone();
            let face = face.clone();
            move || Self::run_thread(need_new, image, classifier, face)
        });

        Self {
            image,
            need_new,
            face,
        }
    }

    /// Provides a new frame.
    ///
    /// This will discard the current frame if the system has not calculated
    /// a new face yet.
    pub fn provide_image(&self, mat: &Mat) {
        let need_new = self
            .need_new
            .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
            .map_or_else(|e| e, |v| v);

        if !need_new {
            return;
        }

        let mut image = self.image.lock().unwrap();
        *image = Some(mat.clone())
    }

    /// Returns the latest detection, or `None` before the first face.
    pub fn face(&self) -> Option<Detection> {
        let face = self.face.lock().unwrap();
        *face
    }

    fn run_thread(
        need_new: Arc<AtomicBool>,
        image: Arc<Mutex<Option<Mat>>>,
        mut classifier: CascadeClassifier,
        detected_face: Arc<Mutex<Option<Detection>>>,
    ) {
        let mut latest: Option<Detection> = None;

        loop {
            let image = {
                let mut image_guard = image.lock().unwrap();
                image_guard.take()
            };
            need_new.store(true, Ordering::Release);

            if let Some(image) = image {
                let preprocessed = Self::preprocess_image(&image).unwrap();
                let face = Self::detect_face(&mut classifier, preprocessed).unwrap();

                latest = Self::next_detection(latest, face);
                *detected_face.lock().unwrap() = latest;
            }

            // TODO: Sleep until a new image has arrived.
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Returns the detection after a run that found `face`.
    ///
    /// Without a face, the previous detection stays and is marked as not fresh.
    fn next_detection(previous: Option<Detection>, face: Option<Rect>) -> Option<Detection> {
        let Some(rect) = face else {
            return previous.map(|detection| Detection {
                fresh: false,
                ..detection
            });
        };

        let sequence = previous.map_or(0, |detection| detection.sequence.wrapping_add(1));

        Some(Detection {
            rect,
            fresh: true,
            sequence,
        })
    }

    fn preprocess_image(frame: &Mat) -> Result<Mat, opencv::Error> {
        let gray = Self::convert_to_grayscale(frame)?;
        let reduced = Self::reduce_image_size(&gray, Self::SCALE_FACTOR)?;
        Self::equalize_image(&reduced)
    }

    fn convert_to_grayscale(frame: &Mat) -> Result<Mat, opencv::Error> {
        let mut gray = Mat::default();
        cvt_color(frame, &mut gray, COLOR_BGR2GRAY, 0)?;
        Ok(gray)
    }

    fn reduce_image_size(image: &Mat, factor: f64) -> Result<Mat, opencv::Error> {
        // Destination size is determined by scaling `factor`, not by target size.
        const SIZE_AUTO: Size = Size {
            width: 0,
            height: 0,
        };
        let mut reduced = Mat::default();
        resize(
            image,
            &mut reduced,
            SIZE_AUTO,
            factor, // fx
            factor, // fy
            INTER_LINEAR,
        )?;
        Ok(reduced)
    }

    fn equalize_image(reduced: &Mat) -> Result<Mat, opencv::Error> {
        let mut equalized = Mat::default();
        equalize_hist(reduced, &mut equalized)?;
        Ok(equalized)
    }

    fn detect_face(
        classifier: &mut CascadeClassifier,
        image: Mat,
    ) -> Result<Option<Rect>, opencv::Error> {
        const SCALE_FACTOR: f64 = 1.1;
        const MIN_NEIGHBORS: i32 = 2;
        const FLAGS: i32 = 0;
        const MIN_FACE_SIZE: Size = Size {
            width: 30,
            height: 30,
        };
        const MAX_FACE_SIZE: Size = Size {
            width: 0,
            height: 0,
        };

        let mut faces = Vector::<Rect>::new();
        classifier.detect_multi_scale(
            &image,
            &mut faces,
            SCALE_FACTOR,
            MIN_NEIGHBORS,
            FLAGS,
            MIN_FACE_SIZE,
            MAX_FACE_SIZE,
        )?;

        if let Some(face) = faces.into_iter().next() {
            // Trim the face width down a bit.
            let scaled_width = ((face.width * Self::SCALE_FACTOR_INV) as f32 * 0.8) as _;
            let width_delta = (face.width * Self::SCALE_FACTOR_INV) - scaled_width;
            let half_width_delta = width_delta / 2;

            let scaled_face = Rect {
                x: face.x * Self::SCALE_FACTOR_INV + half_width_delta,
                y: face.y * Self::SCALE_FACTOR_INV,
                width: scaled_width,
                height: face.height * Self::SCALE_FACTOR_INV,
            };

            Ok(Some(scaled_face))
        } else {
            Ok(None)
        }
    }
}
