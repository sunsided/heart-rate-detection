//! Skin regions inside a face box and their mean color.

use opencv::core::{mean, no_array, Rect, Size};
use opencv::prelude::*;

/// Forehead region relative to the point between the eyes, in eye distances.
///
/// The values are the x offset of the left edge, the y offset of the top edge
/// (negative is up), the width and the height. The region ends above the eyebrows.
const FOREHEAD: [f64; 4] = [-0.5, -1.1, 1.0, 0.65];

/// Cheek region relative to each eye, in eye distances, in the order of [`FOREHEAD`].
///
/// The region is below the eye and above the nose tip, where a beard rarely grows.
const CHEEK: [f64; 4] = [-0.25, 0.35, 0.5, 0.3];

/// Returns the forehead and cheek regions for the right and left eye positions `eyes`.
///
/// The region sizes scale with the eye distance, so they fit any face size.
/// The result does not include regions that are fully outside a frame of size `frame`.
pub fn regions(eyes: [[f64; 2]; 2], frame: Size) -> Vec<Rect> {
    let [[rx, ry], [lx, ly]] = eyes;
    let distance = (lx - rx).hypot(ly - ry);
    let between = [f64::midpoint(rx, lx), f64::midpoint(ry, ly)];

    // shortcut: the regions are axis-aligned and ignore head roll; rotate them with the eye line if tilted heads matter.
    [(between, FOREHEAD), ([rx, ry], CHEEK), ([lx, ly], CHEEK)]
        .iter()
        .filter_map(|&(anchor, shape)| clip(place(anchor, shape, distance), frame))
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

/// Places `shape` (in eye distances) at `anchor`, scaled by `distance` pixels per eye distance.
#[expect(
    clippy::cast_possible_truncation,
    reason = "anchor and distance come from landmarks inside the frame, so the pixels fit in i32"
)]
fn place(anchor: [f64; 2], [x, y, width, height]: [f64; 4], distance: f64) -> Rect {
    Rect::new(
        (anchor[0] + x * distance).round() as i32,
        (anchor[1] + y * distance).round() as i32,
        (width * distance).round() as i32,
        (height * distance).round() as i32,
    )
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

    /// Eye positions that `YuNet` finds in `images/test.jpg`.
    const TEST_EYES: [[f64; 2]; 2] = [[278.0, 144.0], [372.0, 145.0]];

    #[test]
    fn regions_avoid_eyes_and_brows() {
        let regions = regions(TEST_EYES, Size::new(640, 480));

        assert_eq!(regions.len(), 3);
        let [forehead, right_cheek, left_cheek] = [regions[0], regions[1], regions[2]];
        assert!(
            forehead.y + forehead.height < 110,
            "forehead ends above the brows: {forehead:?}"
        );
        for cheek in [right_cheek, left_cheek] {
            assert!(
                cheek.y > 170 && cheek.y + cheek.height <= 210,
                "cheek below the eye, above the beard: {cheek:?}"
            );
        }
    }

    #[test]
    fn regions_clip_to_the_frame() {
        let frame = Size::new(640, 480);
        let eyes = [[560.0, 30.0], [630.0, 30.0]];

        for region in regions(eyes, frame) {
            assert!(region.x >= 0 && region.y >= 0, "{region:?}");
            assert!(region.x + region.width <= frame.width, "{region:?}");
            assert!(region.y + region.height <= frame.height, "{region:?}");
        }
    }
}
