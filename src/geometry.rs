//! Pixel rectangles and frame sizes.

/// A rectangle in whole pixels. `x` and `y` give the top-left corner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    /// Left edge in pixels.
    pub x: i32,
    /// Top edge in pixels.
    pub y: i32,
    /// Width in pixels. Not negative for a valid rectangle.
    pub width: i32,
    /// Height in pixels. Not negative for a valid rectangle.
    pub height: i32,
}

impl Rect {
    /// Makes a rectangle from its top-left corner and its size.
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns the area in square pixels. The area saturates at `i32::MAX`.
    pub const fn area(self) -> i32 {
        self.width.saturating_mul(self.height)
    }
}

/// The size of a frame in pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Size {
    /// Width in pixels.
    pub width: i32,
    /// Height in pixels.
    pub height: i32,
}

impl Size {
    /// Makes a size from `width` and `height` in pixels.
    pub const fn new(width: i32, height: i32) -> Self {
        Self { width, height }
    }
}
