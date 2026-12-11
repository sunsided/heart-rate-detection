//! Skin regions inside a face box and their mean color.

use crate::frame::Frame;
use crate::geometry::{Rect, Size};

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

/// Returns the mean color of all pixels in `regions` as RGB from 0 to 1.
///
/// Regions that are not fully inside `frame` are skipped. Returns `None` when
/// no pixel remains.
pub fn mean_rgb(frame: &Frame, regions: &[Rect]) -> Option<[f64; 3]> {
    let mut sums = [0_u64; 3];
    let mut count = 0_u64;
    for row in regions
        .iter()
        .filter_map(|&region| frame.rows(region))
        .flatten()
    {
        for pixel in row.as_chunks::<3>().0 {
            for (sum, &value) in sums.iter_mut().zip(pixel) {
                *sum += u64::from(value);
            }
        }

        count += u64::try_from(row.len() / 3).expect("a row length fits in u64");
    }

    (count > 0).then(|| sums.map(|sum| to_f64(sum) / (to_f64(count) * 255.0)))
}

/// Converts a pixel sum to `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "sums of 8-bit values over one frame stay far below 2^53, so f64 holds them exactly"
)]
fn to_f64(value: u64) -> f64 {
    value as f64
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
    fn mean_color_keeps_the_channel_order() {
        let frame = Frame::new(4, 4, [200, 100, 50].repeat(16)).expect("16 pixels");

        let rgb = mean_rgb(&frame, &[Rect::new(1, 1, 2, 2)]).expect("4 pixels");

        let expected = [200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0];
        assert!(
            rgb.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12),
            "{rgb:?}"
        );
        assert_eq!(mean_rgb(&frame, &[Rect::new(3, 3, 2, 2)]), None);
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
