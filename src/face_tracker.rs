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

use minikalman::models::motion::constant_velocity;
use minikalman::prelude::*;
use minikalman::regular::builder::{
    KalmanFilterBuilder, KalmanFilterObservationType, KalmanFilterType,
};
use opencv::core::Rect;

/// Time step of the motion model: one camera frame.
///
/// Velocities are thus in pixels per frame.
const FRAME_STEP: f64 = 1.0;

/// Acceleration variance of the box center in (pixels per frame²)².
const CENTER_ACCELERATION_VARIANCE: f64 = 0.5;

/// Acceleration variance of the box size in (pixels per frame²)².
///
/// The size changes only when the face moves toward or away from the camera.
const SIZE_ACCELERATION_VARIANCE: f64 = 0.05;

/// Variance of the detected box center in pixels².
///
/// The Haar detector jitters by approximately 4 pixels.
const CENTER_MEASUREMENT_VARIANCE: f64 = 16.0;

/// Variance of the detected box size in pixels².
const SIZE_MEASUREMENT_VARIANCE: f64 = 36.0;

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

/// Tracks the face box from frame to frame.
pub struct FaceTracker {
    /// One filter each for center x, center y, width and height. `None` before the first detection.
    axes: Option<[Axis; 4]>,
    /// Number of frames since the last detection.
    coast_frames: u32,
}

impl FaceTracker {
    /// Makes a tracker that has no face yet.
    pub fn new() -> Self {
        Self {
            axes: None,
            coast_frames: 0,
        }
    }

    /// Advances the tracker by one camera frame and returns the box for this frame.
    ///
    /// Give `detection` only for a detection that the tracker has not seen yet.
    /// Returns `None` until the first detection.
    pub fn step(&mut self, detection: Option<Rect>) -> Option<Rect> {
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

    /// Blends `detection` into the axes, or restarts the axes at `detection` after a jump.
    fn update(&mut self, detection: Rect) {
        self.coast_frames = 0;
        let measured = axis_values(detection);

        let overlaps = self
            .estimate()
            .is_some_and(|estimate| iou(estimate, detection) >= SNAP_IOU);

        match &mut self.axes {
            Some(axes) if overlaps => {
                for (axis, value) in axes.iter_mut().zip(measured) {
                    axis.correct(value);
                }
            }
            _ => self.axes = Some(start_axes(measured)),
        }
    }

    /// Returns the current box in whole pixels, or `None` before the first detection.
    fn estimate(&self) -> Option<Rect> {
        let [cx, cy, width, height] = self.axes.as_ref()?.each_ref().map(Axis::position);

        Some(to_rect(cx, cy, width, height))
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

/// Makes the four axes at the measured center x, center y, width and height.
fn start_axes([cx, cy, width, height]: [f64; 4]) -> [Axis; 4] {
    [
        Axis::new(
            cx,
            CENTER_ACCELERATION_VARIANCE,
            CENTER_MEASUREMENT_VARIANCE,
        ),
        Axis::new(
            cy,
            CENTER_ACCELERATION_VARIANCE,
            CENTER_MEASUREMENT_VARIANCE,
        ),
        Axis::new(width, SIZE_ACCELERATION_VARIANCE, SIZE_MEASUREMENT_VARIANCE),
        Axis::new(
            height,
            SIZE_ACCELERATION_VARIANCE,
            SIZE_MEASUREMENT_VARIANCE,
        ),
    ]
}

/// Returns the center x, center y, width and height of `rect` in pixels.
fn axis_values(rect: Rect) -> [f64; 4] {
    let width = f64::from(rect.width);
    let height = f64::from(rect.height);

    [
        f64::from(rect.x) + width / 2.0,
        f64::from(rect.y) + height / 2.0,
        width,
        height,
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
            let estimate = tracker
                .step(detection)
                .expect("the first frame has a detection");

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

    #[test]
    fn resets_on_a_jump() {
        let mut tracker = FaceTracker::new();
        tracker.step(Some(Rect::new(100, 100, 100, 100)));

        let jumped = Rect::new(400, 100, 100, 100);
        let estimate = tracker.step(Some(jumped)).expect("a face is estimate");

        assert_eq!(estimate, jumped);
    }

    #[test]
    fn stops_after_losing_the_face() {
        let mut tracker = FaceTracker::new();
        for frame in 0..30 {
            tracker.step(Some(true_box(frame)));
        }

        let at_loss = tracker.step(None).expect("a face is estimate");
        let mut later = at_loss;
        for _ in 0..100 {
            later = tracker.step(None).expect("a face is estimate");
        }

        let drift = (later.x - at_loss.x).abs();
        assert!(
            drift <= 2 * 2 * i32::try_from(MAX_COAST_FRAMES).expect("small constant"),
            "drift {drift}"
        );
    }
}
