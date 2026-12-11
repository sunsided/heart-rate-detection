//! Skin regions inside a face box and their mean color.

use opencv::core::{mean, no_array, Rect, Size};
use opencv::prelude::*;

/// Skin regions as fractions of the face box: x, y, width and height.
///
/// The regions are the forehead and the upper cheeks below the eyes. These
/// areas have little hair, few edges and a strong pulse signal. The Haar face
/// box starts near the middle of the forehead, so the forehead region starts
/// above the box (negative y). The eyes are at approximately 36 % of the box
/// height and a beard can start a little above 55 %, so the cheek regions are
/// from 40 % to 54 %.
const REGIONS: [[f64; 4]; 3] = [
    [0.20, -0.20, 0.60, 0.42],
    [0.12, 0.40, 0.26, 0.14],
    [0.62, 0.40, 0.26, 0.14],
];

/// Returns the skin regions of `face`, clipped to a frame of size `frame`.
///
/// The result does not include regions that are fully outside the frame.
pub fn regions(face: Rect, frame: Size) -> Vec<Rect> {
    REGIONS
        .iter()
        .filter_map(|&fractions| clip(scale(face, fractions), frame))
        .collect()
}

/// Returns the area-weighted mean color of `regions` as RGB from 0 to 1.
///
/// `frame` is a BGR image with 8 bits per channel. Returns `None` when the
/// regions have no area.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when a region is not inside `frame`.
pub fn mean_rgb(frame: &Mat, regions: &[Rect]) -> opencv::Result<Option<[f64; 3]>> {
    let mut sums = [0.0; 3];
    let mut total_area = 0.0;
    for &region in regions {
        let area = f64::from(region.area());
        let bgr = mean(&Mat::roi(frame, region)?, &no_array())?;

        sums[0] += bgr[2] * area;
        sums[1] += bgr[1] * area;
        sums[2] += bgr[0] * area;
        total_area += area;
    }

    if total_area <= 0.0 {
        return Ok(None);
    }

    Ok(Some(sums.map(|sum| sum / (total_area * 255.0))))
}

/// Returns the part of `face` that `fractions` (x, y, width, height) selects.
fn scale(face: Rect, [x, y, width, height]: [f64; 4]) -> Rect {
    Rect::new(
        face.x.saturating_add(to_pixels(face.width, x)),
        face.y.saturating_add(to_pixels(face.height, y)),
        to_pixels(face.width, width),
        to_pixels(face.height, height),
    )
}

/// Returns `fraction` of `length` in whole pixels.
#[expect(
    clippy::cast_possible_truncation,
    reason = "fraction is from -1 to 1, so the result is within +-length and fits in i32"
)]
fn to_pixels(length: i32, fraction: f64) -> i32 {
    (f64::from(length) * fraction).round() as i32
}

/// Clips `rect` to a frame of size `frame`, or returns `None` if no area stays.
pub fn clip(rect: Rect, frame: Size) -> Option<Rect> {
    let left = rect.x.clamp(0, frame.width);
    let top = rect.y.clamp(0, frame.height);
    let right = rect.x.saturating_add(rect.width).clamp(0, frame.width);
    let bottom = rect.y.saturating_add(rect.height).clamp(0, frame.height);

    (right > left && bottom > top).then(|| Rect::new(left, top, right - left, bottom - top))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_stay_inside_the_face_and_the_forehead() {
        let face = Rect::new(100, 50, 200, 240);
        let frame = Size::new(640, 480);
        let forehead_top = face.y - to_pixels(face.height, 0.20);

        let regions = regions(face, frame);

        assert_eq!(regions.len(), 3);
        for region in regions {
            assert!(region.x >= face.x && region.x + region.width <= face.x + face.width);
            assert!(region.y >= forehead_top && region.y + region.height <= face.y + face.height);
        }
    }

    #[test]
    fn regions_clip_to_the_frame() {
        let face = Rect::new(500, 300, 200, 240);
        let frame = Size::new(640, 480);

        for region in regions(face, frame) {
            assert!(region.x + region.width <= frame.width, "{region:?}");
            assert!(region.y + region.height <= frame.height, "{region:?}");
        }
    }
}
