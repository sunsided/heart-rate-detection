//! Camera frames as plain RGB pixels.

use crate::geometry::{Rect, Size};

/// One camera frame with 8-bit RGB pixels, row by row, without padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Width in pixels.
    width: usize,
    /// Height in pixels.
    height: usize,
    /// The pixels, `width × height × 3` bytes in R, G, B order.
    rgb: Vec<u8>,
}

impl Frame {
    /// Makes a frame from `rgb` pixels of `width × height`.
    ///
    /// Returns `None` when `rgb` does not hold exactly `width × height × 3` bytes,
    /// or when a side does not fit in `i32`.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Option<Self> {
        let expected = width.checked_mul(height)?.checked_mul(3)?;
        let fits = i32::try_from(width).is_ok() && i32::try_from(height).is_ok();

        (rgb.len() == expected && fits).then_some(Self { width, height, rgb })
    }

    /// Returns the width in pixels.
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Returns the height in pixels.
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Returns the pixels, `width × height × 3` bytes in R, G, B order.
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }

    /// Returns the frame size as signed pixel counts.
    pub fn size(&self) -> Size {
        Size::new(
            i32::try_from(self.width).expect("checked in Frame::new"),
            i32::try_from(self.height).expect("checked in Frame::new"),
        )
    }

    /// Returns the pixels of `region` row by row, each row as R, G, B bytes.
    ///
    /// Returns `None` when `region` is not fully inside the frame.
    pub fn rows(&self, region: Rect) -> Option<impl Iterator<Item = &[u8]>> {
        let left = usize::try_from(region.x).ok()?;
        let top = usize::try_from(region.y).ok()?;
        let width = usize::try_from(region.width).ok()?;
        let height = usize::try_from(region.height).ok()?;
        if left + width > self.width || top + height > self.height {
            return None;
        }

        let stride = self.width * 3;
        Some(
            self.rgb
                .chunks_exact(stride)
                .skip(top)
                .take(height)
                .map(move |row| &row[left * 3..(left + width) * 3]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_need_exactly_three_bytes_per_pixel() {
        assert!(Frame::new(2, 2, vec![0; 12]).is_some());
        assert!(Frame::new(2, 2, vec![0; 11]).is_none());
        assert!(Frame::new(usize::MAX, 2, Vec::new()).is_none());
    }

    #[test]
    fn rows_stay_inside_the_frame() {
        let frame = Frame::new(3, 2, (0..18).collect()).expect("6 pixels");

        let rows: Vec<&[u8]> = frame.rows(Rect::new(1, 1, 2, 1)).expect("inside").collect();

        assert_eq!(rows, [&[12, 13, 14, 15, 16, 17][..]]);
        assert!(frame.rows(Rect::new(2, 0, 2, 1)).is_none());
        assert!(frame.rows(Rect::new(-1, 0, 1, 1)).is_none());
    }
}
