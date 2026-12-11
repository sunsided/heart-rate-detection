//! Background face detection with [`YuNet`].

use crate::face_tracker::FacePose;
use crate::yunet::{Face, YuNet};
use opencv::core::Rect;
use opencv::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;
use tract_onnx::prelude::TractResult;

/// Runs face detection on a background thread, one frame at a time.
pub struct FaceDetector {
    /// The frame that waits for the next detection run. `None` while the thread works.
    image: Arc<Mutex<Option<Mat>>>,
    /// `true` when the thread is ready for a new frame.
    need_new: Arc<AtomicBool>,
    /// The latest detection. `None` before the first face.
    face: Arc<Mutex<Option<Detection>>>,
}

/// The latest result of the face detector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Face box and eye positions in full-frame pixels.
    pub pose: FacePose,
    /// `true` if the latest detection run found this face.
    ///
    /// `false` if the latest run found no face, and `pose` is the previous face.
    pub fresh: bool,
    /// Number of the detection run that found `pose`.
    ///
    /// The number increases by 1 for each found face, so a changed number marks a new detection.
    pub sequence: u64,
}

impl FaceDetector {
    /// Loads the `YuNet` model from `model_path` and starts the detection thread.
    ///
    /// # Errors
    ///
    /// Returns an error when the model cannot be loaded.
    pub fn new(model_path: &Path) -> TractResult<Self> {
        let model = YuNet::load(model_path)?;
        let image = Arc::new(Mutex::new(None));
        let need_new = Arc::new(AtomicBool::new(true));
        let face = Arc::new(Mutex::new(None));

        thread::spawn({
            let image = Arc::clone(&image);
            let need_new = Arc::clone(&need_new);
            let face = Arc::clone(&face);
            move || run_thread(&model, &need_new, &image, &face)
        });

        Ok(Self {
            image,
            need_new,
            face,
        })
    }

    /// Hands a BGR frame to the detection thread.
    ///
    /// The frame is dropped if the thread still works on the previous frame.
    pub fn provide_image(&self, mat: &Mat) {
        let ready = self
            .need_new
            .compare_exchange(true, false, Ordering::Acquire, Ordering::Relaxed)
            .is_ok();
        if ready {
            *lock(&self.image) = Some(mat.clone());
        }
    }

    /// Returns the latest detection, or `None` before the first face.
    pub fn face(&self) -> Option<Detection> {
        *lock(&self.face)
    }
}

/// Detects faces in each handed-over frame and publishes the results.
fn run_thread(
    model: &YuNet,
    need_new: &AtomicBool,
    image: &Mutex<Option<Mat>>,
    detected_face: &Mutex<Option<Detection>>,
) {
    let mut latest: Option<Detection> = None;
    loop {
        let frame = lock(image).take();
        need_new.store(true, Ordering::Release);

        if let Some(frame) = frame {
            match detect(model, &frame) {
                Ok(face) => {
                    latest = next_detection(latest, face);
                    *lock(detected_face) = latest;
                }
                Err(e) => eprintln!("Face detection failed: {e}"),
            }
        }

        // TODO: Sleep until a new image has arrived.
        thread::sleep(Duration::from_millis(10));
    }
}

/// Runs `YuNet` on a continuous 8-bit BGR `frame` and returns the face pose.
///
/// # Errors
///
/// Returns an error when the frame is not continuous 8-bit BGR, is larger
/// than the model input, or when the model fails.
fn detect(model: &YuNet, frame: &Mat) -> TractResult<Option<FacePose>> {
    let width = usize::try_from(frame.cols())?;
    let height = usize::try_from(frame.rows())?;
    let bgr = frame.data_bytes()?;

    Ok(model.detect(bgr, width, height)?.map(to_pose))
}

/// Converts a `YuNet` face to a pose in whole-pixel box coordinates.
#[expect(
    clippy::cast_possible_truncation,
    reason = "YuNet boxes are within the 640 × 640 model input, so they fit in i32"
)]
fn to_pose(face: Face) -> FacePose {
    let [right_eye, left_eye, ..] = face.landmarks;

    FacePose {
        rect: Rect::new(
            face.x.round() as i32,
            face.y.round() as i32,
            face.width.round() as i32,
            face.height.round() as i32,
        ),
        eyes: [right_eye, left_eye].map(|[x, y]| [f64::from(x), f64::from(y)]),
    }
}

/// Returns the detection after a run that found `face`.
///
/// Without a face, the previous detection stays and is marked as not fresh.
fn next_detection(previous: Option<Detection>, face: Option<FacePose>) -> Option<Detection> {
    let Some(pose) = face else {
        return previous.map(|detection| Detection {
            fresh: false,
            ..detection
        });
    };

    let sequence = previous.map_or(0, |detection| detection.sequence.wrapping_add(1));

    Some(Detection {
        pose,
        fresh: true,
        sequence,
    })
}

/// Locks `mutex` and also accepts a poisoned lock.
///
/// The shared values are plain data that each write replaces in full.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
