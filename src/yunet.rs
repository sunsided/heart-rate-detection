//! `YuNet` face detection with five landmarks, run with `tract`.
//!
//! The model is `face_detection_yunet_2023mar.onnx` from the `OpenCV` model zoo
//! (MIT license, see `models/face_detection_yunet.LICENSE`). It has a fixed
//! input of 640 × 640 pixels. Smaller frames are padded with black at the
//! right and bottom, so the output coordinates are frame coordinates.
//!
//! The post-processing follows `cv::FaceDetectorYN` in `OpenCV`.

use std::path::Path;
use tract_onnx::prelude::*;

/// Width and height in pixels of the model input.
pub const INPUT_SIZE: usize = 640;

/// Strides of the three output scales, in pixels per cell.
const STRIDES: [usize; 3] = [8, 16, 32];

/// Lowest score that counts as a face, from 0 to 1.
const MIN_SCORE: f32 = 0.6;

/// The optimized, runnable model.
type Model = Arc<TypedRunnableModel>;

/// A detected face in frame pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Face {
    /// Left edge of the face box.
    pub x: f32,
    /// Top edge of the face box.
    pub y: f32,
    /// Width of the face box.
    pub width: f32,
    /// Height of the face box.
    pub height: f32,
    /// Landmarks: right eye, left eye, nose tip, right and left mouth corner.
    ///
    /// Right and left are from the view of the person, so the right eye is on
    /// the left side of the image.
    pub landmarks: [[f32; 2]; 5],
    /// Detection score from 0 to 1.
    pub score: f32,
}

/// The `YuNet` face detector.
pub struct YuNet {
    /// The model, ready to run on one 640 × 640 BGR tensor.
    model: Model,
}

impl YuNet {
    /// Loads the model from the ONNX file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read or the model cannot be optimized.
    pub fn load(path: &Path) -> TractResult<Self> {
        let input_size = i64::try_from(INPUT_SIZE).expect("640 fits in i64");
        let model = tract_onnx::onnx()
            .model_for_path(path)?
            .with_input_fact(0, f32::fact([1, 3, input_size, input_size]).into())?
            .into_optimized()?
            .into_runnable()?;

        Ok(Self { model })
    }

    /// Finds the face with the highest score in an RGB image with 8 bits per channel.
    ///
    /// `rgb` holds `width × height × 3` bytes, row by row. Returns `Ok(None)`
    /// when no face reaches the minimum score.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is larger than [`INPUT_SIZE`], when
    /// `rgb` has the wrong length, or when the model fails.
    pub fn detect(&self, rgb: &[u8], width: usize, height: usize) -> TractResult<Option<Face>> {
        if width > INPUT_SIZE || height > INPUT_SIZE || rgb.len() != width * height * 3 {
            return Err(TractError::msg(format!(
                "expected an RGB image of at most {INPUT_SIZE} × {INPUT_SIZE} pixels"
            )));
        }

        let outputs = self
            .model
            .run(tvec!(input_tensor(rgb, width, height)?.into()))?;
        let mut best: Option<Face> = None;
        for (scale, &stride) in STRIDES.iter().enumerate() {
            let heads = Heads::from_outputs(&outputs, scale)?;
            if let Some(face) = heads.best_face(stride) {
                if best.is_none_or(|b| face.score > b.score) {
                    best = Some(face);
                }
            }
        }

        Ok(best)
    }
}

/// Converts an RGB image into a zero-padded BGR NCHW tensor with values from 0 to 255.
///
/// The model expects the planes in blue, green, red order.
///
/// `rgb` holds exactly `width × height × 3` bytes, and both sizes are at most [`INPUT_SIZE`].
///
/// # Errors
///
/// Returns an error only if the tensor shape does not match its data, which the sizes above exclude.
fn input_tensor(rgb: &[u8], width: usize, height: usize) -> TractResult<Tensor> {
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut values = vec![0.0_f32; 3 * plane];
    let (blue, rest) = values.split_at_mut(plane);
    let (green, red) = rest.split_at_mut(plane);

    for (row, pixels) in rgb.chunks_exact(width * 3).take(height).enumerate() {
        let start = row * INPUT_SIZE;
        let channels = blue[start..start + width]
            .iter_mut()
            .zip(&mut green[start..start + width])
            .zip(&mut red[start..start + width]);
        for (((b, g), r), pixel) in channels.zip(pixels.as_chunks::<3>().0) {
            *r = f32::from(pixel[0]);
            *g = f32::from(pixel[1]);
            *b = f32::from(pixel[2]);
        }
    }

    Tensor::from_shape(&[1, 3, INPUT_SIZE, INPUT_SIZE], &values)
}

/// The four output heads of one scale. Each head holds one row per grid cell.
struct Heads<'a> {
    /// Class score per cell.
    class: &'a [f32],
    /// Objectness score per cell.
    objectness: &'a [f32],
    /// Box offsets per cell: center x, center y, log width, log height.
    boxes: &'a [f32],
    /// Landmark offsets per cell: x and y of the five landmarks.
    landmarks: &'a [f32],
}

impl<'a> Heads<'a> {
    /// Takes the heads of `scale` from the 12 model outputs.
    ///
    /// The outputs are ordered as class, objectness, box and landmark heads,
    /// each for the three scales.
    fn from_outputs(outputs: &'a TVec<TValue>, scale: usize) -> TractResult<Self> {
        let head = |kind: usize| -> TractResult<&'a [f32]> {
            outputs
                .get(kind * STRIDES.len() + scale)
                .ok_or_else(|| TractError::msg("the model has fewer than 12 outputs"))?
                .try_as_plain_ram()?
                .as_slice::<f32>()
        };

        Ok(Self {
            class: head(0)?,
            objectness: head(1)?,
            boxes: head(2)?,
            landmarks: head(3)?,
        })
    }

    /// Returns the face with the highest score at this scale, if one reaches [`MIN_SCORE`].
    fn best_face(&self, stride: usize) -> Option<Face> {
        let columns = INPUT_SIZE / stride;
        let (cell, score) = self
            .class
            .iter()
            .zip(self.objectness)
            .map(|(class, objectness)| (class.clamp(0.0, 1.0) * objectness.clamp(0.0, 1.0)).sqrt())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if score < MIN_SCORE {
            return None;
        }

        let offsets = self.boxes.get(cell * 4..cell * 4 + 4)?;
        let points = self.landmarks.get(cell * 10..cell * 10 + 10)?;
        let grid = [cell % columns, cell / columns].map(cell_coordinate);
        let stride = cell_coordinate(stride);
        let to_frame = |offset: f32, axis: usize| (grid[axis] + offset) * stride;

        let width = offsets[2].exp() * stride;
        let height = offsets[3].exp() * stride;
        let mut landmarks = [[0.0; 2]; 5];
        for (landmark, point) in landmarks.iter_mut().zip(points.as_chunks::<2>().0) {
            *landmark = [to_frame(point[0], 0), to_frame(point[1], 1)];
        }

        Some(Face {
            x: to_frame(offsets[0], 0) - width / 2.0,
            y: to_frame(offsets[1], 1) - height / 2.0,
            width,
            height,
            landmarks,
            score,
        })
    }
}

/// Converts a grid coordinate or stride to `f32`.
#[expect(
    clippy::cast_precision_loss,
    reason = "grid coordinates and strides are at most 640, so f32 holds them exactly"
)]
fn cell_coordinate(value: usize) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_face_and_eyes_in_the_test_image() {
        let model = YuNet::load(Path::new("models/face_detection_yunet_2023mar.onnx"))
            .expect("the model loads");
        let image = image::open("images/test.jpg")
            .expect("the test image loads")
            .to_rgb8();
        let rgb: Vec<u8> = image
            .rows()
            .flat_map(|row| row.take(640))
            .flat_map(|pixel| pixel.0)
            .collect();

        let face = model
            .detect(&rgb, 640, 480)
            .expect("the model runs")
            .expect("one face");
        println!("{face:?}");

        // The face is in the upper middle of the image; the eyes are at about y = 135.
        assert!((200.0..260.0).contains(&face.x), "{face:?}");
        let [right_eye, left_eye, ..] = face.landmarks;
        assert!(
            right_eye[0] < left_eye[0],
            "the right eye is on the image left: {face:?}"
        );
        for eye in [right_eye, left_eye] {
            assert!((110.0..160.0).contains(&eye[1]), "eye height {eye:?}");
        }
    }

    #[test]
    fn red_pixels_go_to_the_last_plane() {
        let tensor = input_tensor(&[255, 0, 0], 1, 1).expect("valid shape");
        let view = tensor.try_as_plain_ram().expect("a plain tensor");
        let values = view.as_slice::<f32>().expect("f32 tensor");
        let plane = INPUT_SIZE * INPUT_SIZE;

        assert_eq!(
            [values[0], values[plane], values[2 * plane]],
            [0.0, 0.0, 255.0]
        );
    }
}
