//! The egui window: camera view with overlays, the heart rate panel and the pulse signals.

use crate::geometry;
use crate::spectrogram_view::SpectrogramView;
use crate::worker::{lock, SharedSnapshot, Snapshot};
use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::FontId;
use eframe::egui::{
    self, vec2, Align, CentralPanel, Color32, ColorImage, Key, Layout, Panel, Pos2, ProgressBar,
    Rect, RichText, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2, ViewportCommand,
};
use egui_plot::{Line, Plot, PlotPoints};

/// Accent color for the heart rate and the pulse.
const PULSE_RED: Color32 = Color32::from_rgb(255, 82, 98);

/// Color of values that are not known or not reliable yet.
const MUTED: Color32 = Color32::from_gray(130);

/// Color for good states, such as a fresh face detection.
const GOOD: Color32 = Color32::from_rgb(90, 220, 140);

/// Color for warnings, such as a low frame rate.
const WARN: Color32 = Color32::from_rgb(255, 190, 70);

/// Lowest confidence at which the pipeline accepts a heart rate.
const MIN_CONFIDENCE: f64 = 0.5;

/// Lowest capture rate in frames per second without a warning.
const MIN_GOOD_FPS: f32 = 25.0;

/// Largest opacity of the face tint in the pulse view, from 0 to 1.
const PULSE_TINT_STRENGTH: f64 = 0.45;

/// Sampling rate of the pulse trace in samples per second.
const TRACE_RATE_HZ: f64 = 30.0;

/// The application state that lives between frames of the UI.
pub struct App {
    /// The latest snapshot from the worker.
    shared: SharedSnapshot,
    /// A copy of the snapshot that this UI frame shows.
    snapshot: Option<Snapshot>,
    /// The camera texture. `None` before the first camera frame.
    camera_texture: Option<TextureHandle>,
    /// Number of the camera frame in [`Self::camera_texture`].
    shown_frame: Option<u64>,
    /// `true` when the face flushes red with each beat.
    pulse_view: bool,
    /// The scrolling spectrogram.
    spectrogram: SpectrogramView,
    /// File name of the CSV recording, if there is one.
    recording: Option<String>,
}

impl App {
    /// Makes the UI for the snapshots in `shared`. `recording` names the CSV file, if any.
    pub fn new(shared: SharedSnapshot, recording: Option<String>) -> Self {
        Self {
            shared,
            snapshot: None,
            camera_texture: None,
            shown_frame: None,
            pulse_view: false,
            spectrogram: SpectrogramView::new(),
            recording,
        }
    }

    /// Takes the latest snapshot and uploads its camera frame and spectrum.
    fn refresh(&mut self, ui: &Ui) {
        self.snapshot.clone_from(&lock(&self.shared));
        let Some(snapshot) = &self.snapshot else {
            return;
        };

        self.spectrogram.push(ui, &snapshot.spectrum);
        if self.shown_frame == Some(snapshot.number) {
            return;
        }

        let frame = &snapshot.frame;
        let image = ColorImage::from_rgb([frame.width(), frame.height()], frame.rgb());
        if let Some(texture) = &mut self.camera_texture {
            texture.set(image, TextureOptions::LINEAR);
        } else {
            let texture = ui
                .ctx()
                .load_texture("camera", image, TextureOptions::LINEAR);
            self.camera_texture = Some(texture);
        }

        self.shown_frame = Some(snapshot.number);
    }

    /// Toggles the pulse view on `P` and closes the window on `Esc`.
    fn handle_keys(&mut self, ui: &Ui) {
        let (toggle, close) = ui.input(|i| (i.key_pressed(Key::P), i.key_pressed(Key::Escape)));
        if toggle {
            self.pulse_view = !self.pulse_view;
        }

        if close {
            ui.ctx().send_viewport_cmd(ViewportCommand::Close);
        }
    }

    /// Shows the camera frame, scaled to fit, with the face, skin and pulse overlays.
    fn camera_view(&self, ui: &mut Ui) {
        let (Some(snapshot), Some(texture)) = (&self.snapshot, &self.camera_texture) else {
            ui.centered_and_justified(Ui::spinner);
            return;
        };

        let available = ui.available_rect_before_wrap();
        let frame_size = vec2(
            pixels(snapshot.frame.size().width),
            pixels(snapshot.frame.size().height),
        );
        let scale = (available.width() / frame_size.x).min(available.height() / frame_size.y);
        let view = FrameView {
            rect: Rect::from_center_size(available.center(), frame_size * scale),
            scale,
        };
        ui.allocate_rect(available, egui::Sense::hover());

        let painter = ui.painter_at(available);
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(texture.id(), view.rect, uv, Color32::WHITE);

        let Some(face) = snapshot.face else {
            return;
        };

        let face_rect = view.rect_of(face.rect);
        if self.pulse_view {
            let alpha = opacity(PULSE_TINT_STRENGTH * snapshot.pulse_level.clamp(0.0, 1.0));
            painter.rect_filled(
                face_rect,
                16.0,
                Color32::from_rgba_unmultiplied(255, 30, 50, alpha),
            );
        }

        let face_color = if snapshot.fresh { GOOD } else { WARN };
        painter.rect_stroke(
            face_rect,
            16.0,
            Stroke::new(2.0, face_color),
            StrokeKind::Outside,
        );
        for &region in &snapshot.skin {
            let rect = view.rect_of(region);
            painter.rect_filled(rect, 4.0, Color32::from_rgba_unmultiplied(255, 220, 90, 28));
            painter.rect_stroke(
                rect,
                4.0,
                Stroke::new(1.0, Color32::from_rgb(255, 220, 90)),
                StrokeKind::Inside,
            );
        }

        for eye in face.eyes {
            painter.circle_filled(view.point(eye), 3.0, face_color);
        }
    }

    /// Shows the heart rate, its confidence, the HRV, the camera state and the controls.
    fn reading_panel(&mut self, ui: &mut Ui) {
        let Some(snapshot) = &self.snapshot else {
            ui.label("Waiting for the camera …");
            return;
        };

        let reading = snapshot.reading;
        caption(ui, "HEART RATE");
        let (text, color) = reading.bpm.map_or_else(
            || ("--".to_owned(), MUTED),
            |bpm| (format!("{bpm:.0}"), PULSE_RED),
        );
        let mut job = LayoutJob::default();
        let big = TextFormat::simple(FontId::proportional(72.0), color);
        let unit = TextFormat {
            valign: Align::BOTTOM,
            ..TextFormat::simple(FontId::proportional(20.0), MUTED)
        };
        job.append(&text, 0.0, big);
        job.append("BPM", 8.0, unit);
        ui.label(job);
        let peak = reading
            .peak_bpm
            .map_or_else(|| "--".to_owned(), |bpm| format!("{bpm:.0}"));
        ui.label(RichText::new(format!("spectral peak {peak} BPM")).color(MUTED));
        ui.add_space(8.0);

        let confidence = reading.confidence;
        let bar_color = if confidence >= MIN_CONFIDENCE {
            GOOD
        } else {
            WARN
        };
        ui.add(
            ProgressBar::new(narrow(confidence.clamp(0.0, 1.0)))
                .fill(bar_color)
                .text(format!("confidence {confidence:.2}")),
        );
        ui.label(
            RichText::new(format!("a heart rate needs {MIN_CONFIDENCE:.2} or more"))
                .small()
                .color(MUTED),
        );

        ui.separator();
        caption(ui, "HRV (EXPERIMENTAL)");
        let rmssd = reading
            .rmssd_ms
            .map_or_else(|| "--".to_owned(), |ms| format!("{ms:.0} ms"));
        ui.label(format!("RMSSD {rmssd}"));

        ui.separator();
        caption(ui, "CAMERA");
        let fps_color = if snapshot.fps >= MIN_GOOD_FPS {
            GOOD
        } else {
            WARN
        };
        ui.label(RichText::new(format!("{:.1} fps", snapshot.fps)).color(fps_color));
        if snapshot.fps < MIN_GOOD_FPS {
            ui.label(
                RichText::new("Low frame rate: the scene is too dark. More light helps.")
                    .small()
                    .color(WARN),
            );
        }

        let (face_text, face_color) = match (snapshot.face, snapshot.fresh) {
            (None, _) => ("no face", MUTED),
            (Some(_), true) => ("face tracked", GOOD),
            (Some(_), false) => ("face lost, estimate only", WARN),
        };
        ui.label(RichText::new(face_text).color(face_color));

        ui.separator();
        ui.checkbox(&mut self.pulse_view, "Pulse view (P)");
        if let Some(file) = &self.recording {
            ui.label(RichText::new(format!("● recording to {file}")).color(PULSE_RED));
        }

        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.label(RichText::new("Esc quits").small().color(MUTED));
        });
    }

    /// Shows the pulse wave of the last 10 s and the spectrogram of the last 30 s.
    fn signal_panel(&self, ui: &mut Ui) {
        let Some(snapshot) = &self.snapshot else {
            return;
        };

        caption(ui, "PULSE WAVE · LAST 10 S · DELAYED BY 1.6 S");
        Plot::new("pulse wave")
            .height(90.0)
            .default_x_bounds(-10.0, 0.0)
            .default_y_bounds(-1.1, 1.1)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .allow_double_click_reset(false)
            .show_axes([true, false])
            .show_x(false)
            .show_y(false)
            .show(ui, |plot| {
                let line = Line::new("pulse", PlotPoints::from(trace_points(&snapshot.trace)))
                    .color(PULSE_RED)
                    .width(2.0);
                plot.line(line);
            });

        ui.add_space(6.0);
        caption(ui, "SPECTRUM · PULSE BAND IN BPM · LAST 30 S");
        let height = ui.available_height().max(40.0);
        self.spectrogram
            .show(ui, height, &snapshot.band, snapshot.reading.bpm);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.handle_keys(ui);
        self.refresh(ui);

        Panel::right("reading")
            .exact_size(280.0)
            .show(ui, |ui| self.reading_panel(ui));
        Panel::bottom("signals")
            .exact_size(250.0)
            .show(ui, |ui| self.signal_panel(ui));
        CentralPanel::default().show(ui, |ui| self.camera_view(ui));
    }
}

/// Where a camera frame appears on screen.
struct FrameView {
    /// The screen rectangle of the whole frame.
    rect: Rect,
    /// Screen points per frame pixel.
    scale: f32,
}

impl FrameView {
    /// Returns the screen rectangle of the frame rectangle `rect`.
    fn rect_of(&self, rect: geometry::Rect) -> Rect {
        let min = self.rect.min + vec2(pixels(rect.x), pixels(rect.y)) * self.scale;
        Rect::from_min_size(
            min,
            vec2(pixels(rect.width), pixels(rect.height)) * self.scale,
        )
    }

    /// Returns the screen position of the frame point `[x, y]`.
    fn point(&self, [x, y]: [f64; 2]) -> Pos2 {
        self.rect.min + Vec2::new(narrow(x), narrow(y)) * self.scale
    }
}

/// Shows a small gray section title.
fn caption(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).small().strong().color(MUTED));
}

/// Returns the trace as plot points, with the newest sample at 0 s.
fn trace_points(trace: &[f64]) -> Vec<[f64; 2]> {
    let newest = f64::from(u32::try_from(trace.len()).unwrap_or(u32::MAX)) - 1.0;

    trace
        .iter()
        .zip(0_u32..)
        .map(|(&level, index)| [(f64::from(index) - newest) / TRACE_RATE_HZ, level])
        .collect()
}

/// Converts a pixel coordinate to screen units.
#[expect(
    clippy::cast_precision_loss,
    reason = "pixel coordinates stay far below 2^24, so f32 holds them exactly"
)]
fn pixels(value: i32) -> f32 {
    value as f32
}

/// Converts a value for drawing to `f32`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the values are pixel positions or fractions, so f32 holds them closely enough"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

/// Converts an opacity from 0 to 1 to an alpha byte.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to 0..=1 first, so the result is in 0..=255"
)]
fn opacity(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_trace_sample_is_at_zero() {
        let points = trace_points(&[0.1, 0.2, 0.3, 0.4]);

        assert_eq!(points.last(), Some(&[0.0, 0.4]));
        assert!((points[0][0] + 0.1).abs() < 1e-12, "{points:?}");
    }
}
