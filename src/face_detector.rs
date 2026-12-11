//! Background face detection with [`YuNet`].

use crate::face_tracker::FacePose;
use crate::yunet::{Face, YuNet, INPUT_SIZE};
use opencv::core::{Rect, Size};
use opencv::imgproc::{resize, INTER_AREA};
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

/// Runs `YuNet` on a continuous 8-bit BGR `frame` and returns the face pose in frame pixels.
///
/// A frame larger than the model input is scaled down to fit, and the pose is
/// scaled back up to frame pixels.
///
/// # Errors
///
/// Returns an error when the frame is not continuous 8-bit BGR, or when the
/// scaling or the model fails.
fn detect(model: &YuNet, frame: &Mat) -> TractResult<Option<FacePose>> {
    let scale = fit_scale(frame.cols(), frame.rows());
    let scaled;
    let input = if scale < 1.0 {
        let mut resized = Mat::default();
        resize(
            frame,
            &mut resized,
            Size::default(),
            scale,
            scale,
            INTER_AREA,
        )?;
        scaled = resized;
        &scaled
    } else {
        frame
    };

    let width = usize::try_from(input.cols())?;
    let height = usize::try_from(input.rows())?;
    let face = model.detect(input.data_bytes()?, width, height)?;

    Ok(face.map(|face| to_pose(face, scale)))
}

/// Returns the factor that scales a frame of `width × height` pixels to fit the model input.
///
/// The factor is 1 for frames that already fit.
fn fit_scale(width: i32, height: i32) -> f64 {
    let limit = f64::from(u16::try_from(INPUT_SIZE).expect("640 fits in u16"));
    let largest = f64::from(width.max(height).max(1));

    (limit / largest).min(1.0)
}

/// Converts a `YuNet` face found at `scale` to a pose in whole frame pixels.
#[expect(
    clippy::cast_possible_truncation,
    reason = "YuNet boxes are within the 640 × 640 model input, so they fit in i32"
)]
fn to_pose(face: Face, scale: f64) -> FacePose {
    let to_frame = |value: f32| f64::from(value) / scale;
    let [right_eye, left_eye, ..] = face.landmarks;

    FacePose {
        rect: Rect::new(
            to_frame(face.x).round() as i32,
            to_frame(face.y).round() as i32,
            to_frame(face.width).round() as i32,
            to_frame(face.height).round() as i32,
        ),
        eyes: [right_eye, left_eye].map(|[x, y]| [to_frame(x), to_frame(y)]),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_frames_scale_to_fit_the_model() {
        assert!((fit_scale(640, 480) - 1.0).abs() < f64::EPSILON);
        assert!((fit_scale(1280, 720) - 0.5).abs() < f64::EPSILON);
        assert!((fit_scale(1920, 1080) - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn poses_scale_back_to_frame_pixels() {
        let face = Face {
            x: 100.0,
            y: 50.0,
            width: 80.0,
            height: 100.0,
            landmarks: [
                [120.0, 90.0],
                [160.0, 90.0],
                [140.0, 110.0],
                [125.0, 130.0],
                [155.0, 130.0],
            ],
            score: 0.9,
        };

        let pose = to_pose(face, 0.5);

        assert_eq!(pose.rect, Rect::new(200, 100, 160, 200));
        assert_eq!(pose.eyes, [[240.0, 180.0], [320.0, 180.0]]);
    }
}
