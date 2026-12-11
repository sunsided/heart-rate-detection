//! Per-frame face box tracking with Kalman filters.
//!
//! The face detector runs slower than the camera and on its own thread. A
//! raw detection thus jumps from time to time and is old when it arrives.
//! The tracker predicts the box for each camera frame with a constant-velocity
//! model and blends in each new detection. Each box edge thus moves smoothly
//! and follows a moving face without lag.
//!
//! ```mermaid
//! flowchart LR
//!     frame[Camera frame] --> predict[Predict all axes]
//!     predict --> new{New detection?}
//!     new -- no --> output[Box for this frame]
//!     new -- "yes, overlaps" --> correct[Correct all axes]
//!     new -- "yes, jumped" --> reset[Reset all axes]
//!     correct --> output
//!     reset --> output
//! ```

use crate::geometry::Rect;
use minikalman::models::motion::constant_velocity;
use minikalman::prelude::*;
use minikalman::regular::builder::{
    KalmanFilterBuilder, KalmanFilterObservationType, KalmanFilterType,
};

/// Time step of the motion model: one camera frame.
///
/// Velocities are thus in pixels per frame.
const FRAME_STEP: f64 = 1.0;

/// Acceleration variance of the box center in (pixels per frame²)².
const CENTER_ACCELERATION_VARIANCE: f64 = 0.01;

/// Acceleration variance of the box size in (pixels per frame²)².
///
/// The size changes only when the face moves toward or away from the camera.
const SIZE_ACCELERATION_VARIANCE: f64 = 0.001;

/// Variance of the detected box center in pixels².
///
/// The detector jitters by approximately 10 pixels.
const CENTER_MEASUREMENT_VARIANCE: f64 = 100.0;

/// Variance of the detected box size in pixels².
///
/// The detected box size changes by up to 20 % between detections of a still face.
const SIZE_MEASUREMENT_VARIANCE: f64 = 400.0;

/// Initial variance of each state after a reset.
///
/// The position starts at the detection, so its variance is the measurement
/// variance. The velocity is unknown, so its variance is large.
const INITIAL_VELOCITY_VARIANCE: f64 = 100.0;

/// Overlap below which a detection resets the tracker instead of correcting it.
///
/// A low overlap means that the face moved fast or that a different face is in view.
const SNAP_IOU: f64 = 0.3;

/// Number of frames without a detection after which the velocities are set to 0.
///
/// This stops a lost face box from drifting away.
const MAX_COAST_FRAMES: u32 = 15;

/// Number of non-overlapping detections in a row that the tracker needs before it resets.
///
/// A single false detection, for example a face-like pattern in the background,
/// thus does not move the box.
const RESET_CONFIRMATIONS: u32 = 3;

/// Face box and eye positions in frame pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FacePose {
    /// The face box.
    pub rect: Rect,
    /// The right and the left eye as x and y. The right eye is on the image left.
    pub eyes: [[f64; 2]; 2],
}

/// Number of filtered values: box center x and y, box width and height, and both eyes as x and y.
const AXES: usize = 8;

/// Tracks the face box and the eyes from frame to frame.
pub struct FaceTracker {
    /// One filter per value in the order of [`pose_values`]. `None` before the first detection.
    axes: Option<[Axis; AXES]>,
    /// Number of frames since the last detection.
    coast_frames: u32,
    /// Number of non-overlapping detections in a row.
    mismatches: u32,
}

impl FaceTracker {
    /// Makes a tracker that has no face yet.
    pub fn new() -> Self {
        Self {
            axes: None,
            coast_frames: 0,
            mismatches: 0,
        }
    }

    /// Advances the tracker by one camera frame and returns the pose for this frame.
    ///
    /// Give `detection` only for a detection that the tracker has not seen yet.
    /// Returns `None` until the first detection.
    pub fn step(&mut self, detection: Option<FacePose>) -> Option<FacePose> {
        self.predict();
        if let Some(detection) = detection {
            self.update(detection);
        }

        self.estimate()
    }

    /// Moves all axes one frame ahead, and stops them after too many frames without a detection.
    fn predict(&mut self) {
        let Some(axes) = &mut self.axes else {
            return;
        };

        self.coast_frames = self.coast_frames.saturating_add(1);
        let stop = self.coast_frames > MAX_COAST_FRAMES;
        for axis in axes {
            if stop {
                axis.stop();
            }

            axis.predict();
        }
    }

    /// Blends `detection` into the axes, or restarts the axes at `detection` after a confirmed jump.
    ///
    /// A detection that does not overlap the box is ignored until
    /// [`RESET_CONFIRMATIONS`] of them arrive in a row.
    fn update(&mut self, detection: FacePose) {
        let measured = pose_values(detection);
        let overlaps = self
            .estimate()
            .is_some_and(|estimate| iou(estimate.rect, detection.rect) >= SNAP_IOU);

        if let (Some(axes), true) = (&mut self.axes, overlaps) {
            for (axis, value) in axes.iter_mut().zip(measured) {
                axis.correct(value);
            }

            self.coast_frames = 0;
            self.mismatches = 0;
            return;
        }

        self.mismatches = self.mismatches.saturating_add(1);
        if self.axes.is_none() || self.mismatches >= RESET_CONFIRMATIONS {
            self.axes = Some(start_axes(measured));
            self.coast_frames = 0;
            self.mismatches = 0;
        }
    }

    /// Returns the current pose, or `None` before the first detection.
    fn estimate(&self) -> Option<FacePose> {
        let [cx, cy, width, height, rx, ry, lx, ly] =
            self.axes.as_ref()?.each_ref().map(Axis::position);

        Some(FacePose {
            rect: to_rect(cx, cy, width, height),
            eyes: [[rx, ry], [lx, ly]],
        })
    }
}

/// One constant-velocity Kalman filter for a single box value: position and velocity.
struct Axis {
    /// The filter. Its state is `[position, velocity]` in pixels and pixels per frame.
    filter: KalmanFilterType<2, f64>,
    /// The observation of the position.
    observation: KalmanFilterObservationType<2, 1, f64>,
}

impl Axis {
    /// Makes a filter that starts at `position` with an unknown velocity.
    fn new(position: f64, acceleration_variance: f64, measurement_variance: f64) -> Self {
        let builder = KalmanFilterBuilder::<2, f64>::default();
        let mut filter = builder.build();
        let mut observation = builder.observations().build::<1>();
        let model = constant_velocity(FRAME_STEP, acceleration_variance);

        filter
            .state_transition_mut()
            .apply(|a| model.fill_transition(a));
        filter
            .direct_process_noise_mut()
            .apply(|q| model.fill_process_noise(q));
        filter.state_vector_mut().apply(|x| {
            x[0] = position;
            x[1] = 0.0;
        });
        filter.estimate_covariance_mut().apply(|p| {
            p.make_identity();
            p.set_at(0, 0, measurement_variance);
            p.set_at(1, 1, INITIAL_VELOCITY_VARIANCE);
        });

        observation
            .observation_matrix_mut()
            .apply(|h| h.set_at(0, 0, 1.0));
        observation
            .measurement_noise_covariance_mut()
            .apply(|r| r.set_at(0, 0, measurement_variance));

        Self {
            filter,
            observation,
        }
    }

    /// Moves the state one frame ahead.
    fn predict(&mut self) {
        self.filter.predict();
    }

    /// Blends the measured `position` into the state.
    fn correct(&mut self, position: f64) {
        self.observation
            .measurement_vector_mut()
            .apply(|z| z[0] = position);

        // A rejected correction keeps the prediction, which is the best estimate without the measurement.
        let _status = self.filter.correct(&mut self.observation);
    }

    /// Sets the velocity to 0.
    fn stop(&mut self) {
        self.filter.state_vector_mut().apply(|x| x[1] = 0.0);
    }

    /// Returns the estimated position in pixels.
    fn position(&self) -> f64 {
        self.filter
            .state_vector()
            .as_slice()
            .first()
            .copied()
            .unwrap_or_default()
    }
}

/// Makes the axes at the measured values, in the order of [`pose_values`].
///
/// The eyes move with the face, so they use the noise model of the box center.
fn start_axes(values: [f64; AXES]) -> [Axis; AXES] {
    let mut index = 0;

    values.map(|value| {
        let is_size = index == 2 || index == 3;
        index += 1;
        if is_size {
            Axis::new(value, SIZE_ACCELERATION_VARIANCE, SIZE_MEASUREMENT_VARIANCE)
        } else {
            Axis::new(
                value,
                CENTER_ACCELERATION_VARIANCE,
                CENTER_MEASUREMENT_VARIANCE,
            )
        }
    })
}

/// Returns box center x, center y, width, height, right eye x and y, and left eye x and y.
fn pose_values(pose: FacePose) -> [f64; AXES] {
    let width = f64::from(pose.rect.width);
    let height = f64::from(pose.rect.height);
    let [[rx, ry], [lx, ly]] = pose.eyes;

    [
        f64::from(pose.rect.x) + width / 2.0,
        f64::from(pose.rect.y) + height / 2.0,
        width,
        height,
        rx,
        ry,
        lx,
        ly,
    ]
}

/// Makes a rectangle in whole pixels from its center and size.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the values are filtered pixel positions in the frame, so they fit in i32"
)]
fn to_rect(cx: f64, cy: f64, width: f64, height: f64) -> Rect {
    let width = width.max(0.0);
    let height = height.max(0.0);

    Rect::new(
        (cx - width / 2.0).round() as i32,
        (cy - height / 2.0).round() as i32,
        width.round() as i32,
        height.round() as i32,
    )
}

/// Returns the intersection over union of `a` and `b`, from 0 to 1.
fn iou(a: Rect, b: Rect) -> f64 {
    let overlap_width = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let overlap_height = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    if overlap_width <= 0 || overlap_height <= 0 {
        return 0.0;
    }

    let intersection = f64::from(overlap_width) * f64::from(overlap_height);
    let union = f64::from(a.area()) + f64::from(b.area()) - intersection;

    intersection / union
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps `tracker` with a pose whose eyes sit at fixed places in `detection`, and returns the box.
    fn step_rect(tracker: &mut FaceTracker, detection: Option<Rect>) -> Option<Rect> {
        let pose = detection.map(|rect| {
            let eye_y = f64::from(rect.y) + 0.4 * f64::from(rect.height);
            let eye_x = |share: f64| f64::from(rect.x) + share * f64::from(rect.width);
            FacePose {
                rect,
                eyes: [[eye_x(0.3), eye_y], [eye_x(0.7), eye_y]],
            }
        });

        tracker.step(pose).map(|pose| pose.rect)
    }

    /// Number of frames between two detections in the simulation.
    const DETECTION_INTERVAL: i32 = 3;

    /// Returns a deterministic jitter from -3 to 3 pixels for frame `frame`.
    fn jitter(frame: i32) -> i32 {
        (frame * 7919).rem_euclid(7) - 3
    }

    /// Returns the true face box at frame `frame`: it moves right by 2 pixels per frame.
    fn true_box(frame: i32) -> Rect {
        Rect::new(100 + 2 * frame, 80, 120, 150)
    }

    #[test]
    fn follows_a_moving_face_without_lag() {
        let mut tracker = FaceTracker::new();
        let mut last_detection = None;
        let mut tracker_error = 0.0;
        let mut tracker_bias = 0.0;
        let mut hold_error = 0.0;

        for frame in 0..120 {
            let detection = (frame % DETECTION_INTERVAL == 0).then(|| {
                let mut rect = true_box(frame);
                rect.x += jitter(frame);
                rect
            });
            last_detection = detection.or(last_detection);
            let estimate =
                step_rect(&mut tracker, detection).expect("the first frame has a detection");

            if frame >= 30 {
                let truth = f64::from(true_box(frame).x);
                tracker_error += (f64::from(estimate.x) - truth).abs();
                tracker_bias += f64::from(estimate.x) - truth;
                hold_error += (f64::from(last_detection.expect("set on frame 0").x) - truth).abs();
            }
        }

        // 90 frames: the mean signed error shows lag, the mean absolute error shows accuracy.
        let bias = tracker_bias / 90.0;
        assert!(bias.abs() < 0.5, "the tracker lags by {bias} pixels");
        assert!(
            tracker_error < hold_error,
            "tracker error {tracker_error} must be below hold error {hold_error}"
        );
    }

    /// Returns the mean frame-to-frame movement in pixels of the left edge and
    /// the width for a still face with noisy detections on every third frame.
    fn still_face_movement() -> (f64, f64) {
        let mut tracker = FaceTracker::new();
        let mut previous: Option<Rect> = None;
        let (mut edge_moves, mut width_moves) = (0.0, 0.0);
        for frame in 0..300 {
            let detection = (frame % DETECTION_INTERVAL == 0).then(|| {
                let size_noise = 5 * jitter(frame + 1);
                Rect::new(
                    200 + 2 * jitter(frame),
                    100,
                    150 + size_noise,
                    190 + size_noise,
                )
            });
            let estimate =
                step_rect(&mut tracker, detection).expect("the first frame has a detection");

            if let Some(previous) = previous.filter(|_| frame >= 60) {
                edge_moves += f64::from((estimate.x - previous.x).abs());
                width_moves += f64::from((estimate.width - previous.width).abs());
            }

            previous = Some(estimate);
        }

        (edge_moves / 240.0, width_moves / 240.0)
    }

    #[test]
    fn keeps_a_still_face_steady() {
        let (edge, width) = still_face_movement();

        assert!(edge < 0.5, "the left edge moves {edge} pixels per frame");
        assert!(width < 0.5, "the width changes {width} pixels per frame");
    }

    /// Returns the left-edge error in pixels 30 frames after a still face starts to move at 3 pixels per frame.
    fn catch_up_error() -> f64 {
        let mut tracker = FaceTracker::new();
        let true_x = |frame: i32| 200 + 3 * (frame - 60).max(0);
        let mut estimate = None;
        for frame in 0..=90 {
            let detection = (frame % DETECTION_INTERVAL == 0)
                .then(|| Rect::new(true_x(frame) + jitter(frame), 100, 150, 190));
            estimate = step_rect(&mut tracker, detection);
        }

        let estimate = estimate.expect("the first frame has a detection");

        f64::from((estimate.x - true_x(90)).abs())
    }

    #[test]
    fn catches_up_with_a_face_that_starts_to_move() {
        let error = catch_up_error();

        assert!(error <= 10.0, "the box is {error} pixels behind after 1 s");
    }

    #[test]
    fn resets_only_on_a_confirmed_jump() {
        let mut tracker = FaceTracker::new();
        step_rect(&mut tracker, Some(Rect::new(100, 100, 100, 100)));

        let jumped = Rect::new(400, 100, 100, 100);
        for _ in 1..RESET_CONFIRMATIONS {
            let estimate = step_rect(&mut tracker, Some(jumped)).expect("a face is tracked");
            assert!(
                estimate.x < 200,
                "one false detection must not move the box: {estimate:?}"
            );
        }

        let estimate = step_rect(&mut tracker, Some(jumped)).expect("a face is tracked");
        assert_eq!(estimate, jumped);
    }

    #[test]
    fn stops_after_losing_the_face() {
        let mut tracker = FaceTracker::new();
        for frame in 0..30 {
            step_rect(&mut tracker, Some(true_box(frame)));
        }

        let at_loss = step_rect(&mut tracker, None).expect("a face is tracked");
        let mut later = at_loss;
        for _ in 0..100 {
            later = step_rect(&mut tracker, None).expect("a face is tracked");
        }

        let drift = (later.x - at_loss.x).abs();
        assert!(
            drift <= 2 * 2 * i32::try_from(MAX_COAST_FRAMES).expect("small constant"),
            "drift {drift}"
        );
    }
}
