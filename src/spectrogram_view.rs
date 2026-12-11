//! A scrolling spectrogram of the pulse band, drawn as an egui texture.

use crate::pulse::bin_bpm;
use colorgrad::Gradient;
use eframe::egui::{
    pos2, vec2, Align2, Color32, ColorImage, FontId, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Ui,
};
use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

/// Number of columns in the view: 30 s at one column per [`COLUMN_INTERVAL`].
const COLUMNS: usize = 300;

/// Time between two columns.
const COLUMN_INTERVAL: Duration = Duration::from_millis(100);

/// Heart rates that get a label on the frequency axis, in BPM.
const LABELS_BPM: [f64; 5] = [60.0, 90.0, 120.0, 150.0, 180.0];

/// Share of the previous range that stays in the smoothed color range, from 0 to 1.
const RANGE_SMOOTHING: f64 = 0.1;

/// The scrolling spectrogram: time from left to right, frequency from bottom to top.
pub struct SpectrogramView {
    /// The colored columns, oldest first. Each column lists its pixels from top to bottom.
    columns: VecDeque<Vec<Color32>>,
    /// The texture of [`Self::columns`]. `None` before the first column.
    texture: Option<TextureHandle>,
    /// Time of the latest column. `None` before the first column.
    last_column: Option<Instant>,
    /// Smoothed smallest magnitude, the bottom of the color scale.
    min: f64,
    /// Smoothed largest magnitude, the top of the color scale.
    max: f64,
    /// Maps 0 to 1 onto colors.
    palette: Gradient,
}

impl SpectrogramView {
    /// Makes an empty view.
    pub fn new() -> Self {
        Self {
            columns: VecDeque::with_capacity(COLUMNS),
            texture: None,
            last_column: None,
            min: 0.0,
            max: 0.0,
            palette: colorgrad::turbo(),
        }
    }

    /// Adds `spectrum` as the newest column, at most once per [`COLUMN_INTERVAL`].
    ///
    /// The colors scale from the smoothed smallest to the smoothed largest magnitude.
    pub fn push(&mut self, ui: &Ui, spectrum: &[f64]) {
        let now = Instant::now();
        let due = self
            .last_column
            .is_none_or(|last| now.duration_since(last) >= COLUMN_INTERVAL);
        if !due || spectrum.is_empty() {
            return;
        }

        self.last_column = Some(now);
        self.update_range(spectrum);
        let column = self.colors(spectrum);
        if self.columns.len() == COLUMNS {
            self.columns.pop_front();
        }

        self.columns.push_back(column);
        self.upload(ui);
    }

    /// Draws the view at the full available width and `height` points.
    ///
    /// `band` gives the spectrum bins of the columns. `bpm` marks the current heart rate.
    pub fn show(&self, ui: &mut Ui, height: f32, band: &Range<usize>, bpm: Option<f64>) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, self.background());
        if let Some(texture) = &self.texture {
            let filled = rect.width() * share(self.columns.len(), COLUMNS);
            let image_rect = Rect::from_min_max(pos2(rect.right() - filled, rect.top()), rect.max);
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            painter.image(texture.id(), image_rect, uv, Color32::WHITE);
        }

        let label_color = Color32::from_white_alpha(170);
        for label in LABELS_BPM {
            let Some(y) = bpm_y(rect, band, label) else {
                continue;
            };

            painter.hline(
                rect.x_range(),
                y,
                Stroke::new(1.0, Color32::from_white_alpha(25)),
            );
            painter.text(
                pos2(rect.left() + 6.0, y),
                Align2::LEFT_CENTER,
                format!("{label:.0}"),
                FontId::monospace(11.0),
                label_color,
            );
        }

        if let Some(y) = bpm.and_then(|bpm| bpm_y(rect, band, bpm)) {
            let marker = [pos2(rect.right() - 14.0, y), pos2(rect.right(), y)];
            painter.line_segment(marker, Stroke::new(3.0, Color32::WHITE));
        }
    }

    /// Moves the color range toward the smallest and largest magnitude of `spectrum`.
    fn update_range(&mut self, spectrum: &[f64]) {
        let min = spectrum.iter().copied().fold(f64::INFINITY, f64::min);
        let mut max = spectrum.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max <= 1e-4 {
            max = 1.0;
        }

        self.min = min * (1.0 - RANGE_SMOOTHING) + self.min * RANGE_SMOOTHING;
        self.max = max * (1.0 - RANGE_SMOOTHING) + self.max * RANGE_SMOOTHING;
    }

    /// Returns the colors of `spectrum` from the highest bin (top) to the lowest.
    fn colors(&self, spectrum: &[f64]) -> Vec<Color32> {
        let range = self.max - self.min;
        spectrum
            .iter()
            .rev()
            .map(|&value| {
                // A flat spectrum has no range; show it as background.
                let t = if range > f64::EPSILON {
                    (value - self.min) / range
                } else {
                    0.0
                };
                let [r, g, b, _] = self.palette.at(t.clamp(0.0, 1.0)).to_rgba8();
                Color32::from_rgb(r, g, b)
            })
            .collect()
    }

    /// Uploads the columns as a texture that is as wide as the column count.
    fn upload(&mut self, ui: &Ui) {
        let width = self.columns.len();
        let height = self.columns.front().map_or(0, Vec::len);
        let mut pixels = vec![self.background(); width * height];
        for (x, column) in self.columns.iter().enumerate() {
            for (y, &color) in column.iter().enumerate().take(height) {
                pixels[y * width + x] = color;
            }
        }

        let image = ColorImage::new([width, height], pixels);
        if let Some(texture) = &mut self.texture {
            texture.set(image, TextureOptions::NEAREST);
        } else {
            let texture = ui
                .ctx()
                .load_texture("spectrogram", image, TextureOptions::NEAREST);
            self.texture = Some(texture);
        }
    }

    /// Returns the color of the lowest magnitude.
    fn background(&self) -> Color32 {
        let [r, g, b, _] = self.palette.at(0.0).to_rgba8();
        Color32::from_rgb(r, g, b)
    }
}

/// Returns the screen y of `bpm` in `rect` for a column of `band` bins, or `None` outside the band.
fn bpm_y(rect: Rect, band: &Range<usize>, bpm: f64) -> Option<f32> {
    let low = bin_bpm(band.start);
    let high = bin_bpm(band.end.checked_sub(1)?);
    if !(low..=high).contains(&bpm) || high <= low {
        return None;
    }

    let fraction = narrow((bpm - low) / (high - low));
    Some(rect.bottom() - fraction * rect.height())
}

/// Returns `part / whole` as a share from 0 to 1. Both counts are small.
fn share(part: usize, whole: usize) -> f32 {
    let part = u16::try_from(part).unwrap_or(u16::MAX);
    let whole = u16::try_from(whole).unwrap_or(u16::MAX).max(1);

    f32::from(part) / f32::from(whole)
}

/// Converts a screen fraction to `f32`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a fraction from 0 to 1, so f32 holds it closely enough for drawing"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}
