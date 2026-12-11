mod camera;
mod face_detector;
mod face_tracker;
mod fps_counter;
mod pulse;
mod recorder;
mod sample_spectrogram;
mod skin;
mod yunet;

use crate::camera::{CameraCapture, FrameNotification};
use crate::face_detector::FaceDetector;
use crate::face_tracker::{FacePose, FaceTracker};
use crate::pulse::Reading;
use crate::recorder::Recorder;
use crate::sample_spectrogram::SampleSpectrogram;
use colorgrad::Gradient;
use nokhwa::utils::{ApiBackend, CameraIndex};
use opencv::core::{add_weighted, Point, Rect, Scalar, Vec3b, Vector, CV_8UC3};
use opencv::highgui::{imshow, wait_key};
use opencv::imgproc::{line, polylines, put_text, rectangle, FONT_HERSHEY_SIMPLEX, LINE_AA};
use opencv::prelude::*;
use std::path::{Path, PathBuf};
use std::sync;
use std::time::{Duration, Instant};

const KEY_CODE_ESCAPE: i32 = 27;

/// Key that turns the pulse view on and off.
const KEY_CODE_PULSE_VIEW: i32 = b'p' as i32;

/// Height in pixels of the pulse trace strip above the spectrogram.
const TRACE_HEIGHT: i32 = 70;

/// Largest share of red in the face tint of the pulse view, from 0 to 1.
const PULSE_TINT_STRENGTH: f64 = 0.45;
/// The YuNet face detection model, relative to the working directory.
const FACE_MODEL_FILE: &str = "models/face_detection_yunet_2023mar.onnx";

const HISTOGRAM_WIDTH: i32 = 640;
const HISTOGRAM_HEIGHT: i32 = 100;

// TODO: Impractical but fun: Use optical flow to adjust the detected face until the next guess comes in.

// TODO: Heart Rate Variability (~55 to ~105 ms variability for teenagers, ~25 to ~45 for older people)
// TODO: Interbeat Interval (IBI)

fn main() {
    let Some(index) = camera_index_from_args() else {
        return;
    };

    let mut recorder = record_path_from_args().map(|path| match Recorder::create(&path) {
        Ok(recorder) => recorder,
        Err(e) => {
            eprintln!("Cannot create {}: {e}", path.display());
            std::process::exit(1);
        }
    });

    let palette = colorgrad::turbo();
    let face_detector = match FaceDetector::new(Path::new(FACE_MODEL_FILE)) {
        Ok(detector) => detector,
        Err(e) => {
            eprintln!("Cannot load the face model {FACE_MODEL_FILE}: {e}");
            std::process::exit(1);
        }
    };

    let sample_spectrogram = SampleSpectrogram::new();
    let band = sample_spectrogram.band();
    let (min_idx, max_idx) = (band.start, band.end);

    let (notify_sender, new_frame_notification) = sync::mpsc::sync_channel(1);

    let camera = CameraCapture::try_new_from_index(index, notify_sender).unwrap();

    let histogram_background = palette.at(0.0).to_rgba8();

    let mut spectrogram_buffer = Mat::new_rows_cols_with_default(
        HISTOGRAM_HEIGHT,
        HISTOGRAM_WIDTH,
        CV_8UC3,
        Scalar::from_array([
            histogram_background[2] as _,
            histogram_background[1] as _,
            histogram_background[0] as _,
            0.0,
        ]),
    )
    .unwrap();

    let mut display_delay = Instant::now();
    let mut sample_delay = Instant::now();

    let mut min_hist = 0.0;
    let mut max_hist = 0.0;

    let mut face_tracker = FaceTracker::new();
    let mut last_sequence = None;

    let color_red = Scalar::new(0.0, 0.0, 255.0, -1.0);
    let color_green = Scalar::new(0.0, 255.0, 0.0, -1.0);
    let color_skin = Scalar::new(0.0, 255.0, 255.0, -1.0);
    let mut last_reading = Reading::default();
    let mut pulse_view = false;
    let mut trace = Vec::new();

    while let Ok(FrameNotification::NewFrame { fps: _fps }) = new_frame_notification.recv() {
        let mut bgr_buffer = match camera.frame() {
            None => {
                eprintln!("Got an empty buffer");
                continue;
            }
            Some(frame) => frame,
        };

        face_detector.provide_image(&bgr_buffer);

        // The tracker predicts every frame and blends in each detection once.
        let detection = face_detector.face();
        let new_detection = detection.filter(|d| Some(d.sequence) != last_sequence);
        last_sequence = detection.map(|d| d.sequence);
        let tracked_face = face_tracker.step(new_detection.map(|d| d.pose));
        let color = if detection.is_some_and(|d| d.fresh) {
            color_green
        } else {
            color_red
        };

        // Sample the skin before any drawing: the overlays must not leak into the measured color.
        let skin_regions = sample_skin(
            &bgr_buffer,
            tracked_face,
            &sample_spectrogram,
            &mut recorder,
        )
        .unwrap();

        if let (true, Some(face)) = (pulse_view, tracked_face) {
            draw_pulse_tint(&mut bgr_buffer, face.rect, sample_spectrogram.pulse_level()).unwrap();
        }

        if let Some(face) = tracked_face {
            draw_box_around_face(&mut bgr_buffer, face.rect, &color).unwrap();
            for &region in &skin_regions {
                draw_box_around_face(&mut bgr_buffer, region, &color_skin).unwrap();
            }
        }

        let reading = sample_spectrogram.reading();
        if reading != last_reading {
            let [bpm_line, hrv_line] = reading_lines(reading);
            println!("{bpm_line}  {hrv_line}");
            last_reading = reading;
        }

        sample_spectrogram.copy_trace_into(&mut trace);
        draw_pulse_trace(&mut bgr_buffer, &trace).unwrap();
        draw_reading(&mut bgr_buffer, reading, pulse_view).unwrap();

        update_spectrogram_display(
            &palette,
            &sample_spectrogram,
            &mut spectrogram_buffer,
            &mut sample_delay,
            &mut min_hist,
            &mut max_hist,
            min_idx,
            max_idx,
        );

        let rows = bgr_buffer.rows();
        let mut spectrogram_region = Mat::roi_mut(
            &mut bgr_buffer,
            Rect::new(
                0,
                rows - HISTOGRAM_HEIGHT,
                HISTOGRAM_WIDTH,
                HISTOGRAM_HEIGHT,
            ),
        )
        .unwrap();

        spectrogram_buffer.copy_to(&mut spectrogram_region).unwrap();

        if Instant::now() - display_delay > Duration::from_millis(30) {
            display_delay = Instant::now();

            imshow("Image", &bgr_buffer).unwrap();
            match wait_key(1) {
                Ok(KEY_CODE_ESCAPE) => break,
                Ok(KEY_CODE_PULSE_VIEW) => pulse_view = !pulse_view,
                _ => {}
            }
        }
    }
}

/// Adds the latest spectrum as the bottom row of `spectrogram_buffer` at most every 30 ms.
///
/// The row shows the bins from `min_idx` to `max_idx`, scaled to the smoothed
/// minimum and maximum of the band. Then the image scrolls up by one row.
fn update_spectrogram_display(
    palette: &Gradient,
    sample_spectrogram: &SampleSpectrogram,
    mut spectrogram_buffer: &mut Mat,
    sample_delay: &mut Instant,
    min_hist: &mut f64,
    max_hist: &mut f64,
    min_idx: usize,
    max_idx: usize,
) {
    let tbf = Instant::now() - *sample_delay;
    if tbf.as_millis() >= 30 {
        *sample_delay = Instant::now();

        let mut spectrogram_column = Vec::new();
        sample_spectrogram.copy_spectrogram_into(&mut spectrogram_column);

        let mut min = f64::MAX;
        let mut max = f64::MIN;

        let skip = min_idx;
        let take_n = max_idx - min_idx;
        for &value in spectrogram_column.iter().skip(skip).take(take_n) {
            min = min.min(value);
            max = max.max(value);
        }

        if max <= 1e-4 {
            max = 1.0;
        }

        min = min * 0.9 + *min_hist * 0.1;
        max = max * 0.9 + *max_hist * 0.1;

        *min_hist = min;
        *max_hist = max;

        let row = spectrogram_buffer
            .at_row_mut::<Vec3b>(HISTOGRAM_HEIGHT - 1)
            .unwrap();

        let bin_width = (1.0 / (take_n as f64) * (HISTOGRAM_WIDTH as f64)) as usize;

        let range = max - min;
        for (i, &value) in spectrogram_column
            .iter()
            .skip(skip)
            .take(take_n)
            .enumerate()
        {
            // A flat column has no range; show it as background.
            let sample = if range > f64::EPSILON {
                (value - min) / range
            } else {
                0.0
            };
            let color = palette.at(sample);
            let rgb = color.to_rgba8();

            let j = ((i as f64) / (take_n as f64) * (HISTOGRAM_WIDTH as f64)) as usize;
            for j in j..(j + bin_width) {
                row[j] = Vec3b::from_array([rgb[2], rgb[1], rgb[0]]);
            }
        }

        shift_spectrogram(&mut spectrogram_buffer);
    }
}

/// Scrolls `histogram_buffer` up by one row. The bottom row stays as it is.
fn shift_spectrogram(histogram_buffer: &mut Mat) {
    // Source and destination overlap, so copy the source out first.
    let src = Mat::roi(
        histogram_buffer,
        Rect::new(0, 1, HISTOGRAM_WIDTH, HISTOGRAM_HEIGHT - 1),
    )
    .unwrap()
    .try_clone()
    .unwrap();
    let mut dst = Mat::roi_mut(
        histogram_buffer,
        Rect::new(0, 0, HISTOGRAM_WIDTH, HISTOGRAM_HEIGHT - 1),
    )
    .unwrap();
    src.copy_to(&mut dst).unwrap();
}

/// Picks the camera from the first command-line argument.
///
/// No argument selects camera 0, a number selects that camera, and `--list`
/// prints the available cameras. Returns `None` when the program should exit.
fn camera_index_from_args() -> Option<CameraIndex> {
    let Some(arg) = positional_args().next() else {
        return Some(CameraIndex::Index(0));
    };

    if arg == "--list" {
        match nokhwa::query(ApiBackend::Auto) {
            Ok(cameras) if cameras.is_empty() => eprintln!("No cameras found"),
            Ok(cameras) => {
                for camera in cameras {
                    println!("{}: {}", camera.index(), camera.human_name());
                }
            }
            Err(e) => eprintln!("Failed to list cameras: {e}"),
        }
        return None;
    }

    if let Ok(index) = arg.parse() {
        return Some(CameraIndex::Index(index));
    }

    eprintln!("Usage: heart-rate-detection [CAMERA_INDEX] [--record FILE.csv] | --list");
    std::process::exit(2);
}

/// Returns the command-line arguments without the program name and without `--record FILE`.
fn positional_args() -> impl Iterator<Item = String> {
    let mut args = std::env::args().skip(1);
    std::iter::from_fn(move || loop {
        let arg = args.next()?;
        if arg != "--record" {
            return Some(arg);
        }

        args.next();
    })
}

/// Returns the file after `--record` on the command line, if there is one.
fn record_path_from_args() -> Option<PathBuf> {
    std::env::args()
        .skip_while(|arg| arg != "--record")
        .nth(1)
        .map(PathBuf::from)
}

/// Writes the heart rate, its confidence and the experimental HRV in the top-left corner of `frame`.
///
/// The confidence shows also without a heart rate, so that the user can tune
/// the threshold. The first heart rate shows after approximately 14 s.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when the text cannot be drawn.
fn draw_reading(frame: &mut Mat, reading: Reading, pulse_view: bool) -> Result<(), opencv::Error> {
    let [bpm_line, hrv_line] = reading_lines(reading);
    let color = if reading.bpm.is_some() {
        Scalar::new(0.0, 255.0, 0.0, 0.0)
    } else {
        Scalar::new(160.0, 160.0, 160.0, 0.0)
    };

    let view_line = format!("[p] pulse view {}", if pulse_view { "on" } else { "off" });
    let lines = [
        (bpm_line, 0.8, 30),
        (hrv_line, 0.6, 58),
        (view_line, 0.5, 82),
    ];
    for (text, scale, baseline) in lines {
        put_text(
            frame,
            &text,
            Point::new(10, baseline),
            FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            2,
            LINE_AA,
            false,
        )?;
    }

    Ok(())
}

/// Measures the mean skin color of `face` in `frame` and gives it to the pulse pipeline.
///
/// The color also goes to `recorder`, if there is one. A failed write stops the
/// recording and the program continues. Returns the skin regions for display.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when the frame cannot be read.
fn sample_skin(
    frame: &Mat,
    face: Option<FacePose>,
    spectrogram: &SampleSpectrogram,
    recorder: &mut Option<Recorder>,
) -> Result<Vec<Rect>, opencv::Error> {
    let regions = match face {
        Some(face) => skin::regions(face.eyes, frame.size()?),
        None => Vec::new(),
    };
    let rgb = skin::mean_rgb(frame, &regions)?;
    if let Some(rgb) = rgb {
        spectrogram.sample_and_hold(rgb);
    }

    if let Some(Err(e)) = recorder.as_mut().map(|r| r.write(rgb)) {
        eprintln!("Recording stopped: {e}");
        *recorder = None;
    }

    Ok(regions)
}

/// Draws the pulse levels `trace` (oldest first, from -1 to 1) as a line above the spectrogram.
///
/// The line scrolls from right to left and shows the last 10 s of the pulse wave.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when the line cannot be drawn.
fn draw_pulse_trace(frame: &mut Mat, trace: &[f64]) -> Result<(), opencv::Error> {
    let bottom = frame.rows() - HISTOGRAM_HEIGHT;
    let middle = bottom - TRACE_HEIGHT / 2;
    let amplitude = f64::from(TRACE_HEIGHT / 2 - 4);
    let gray = Scalar::new(90.0, 90.0, 90.0, 0.0);
    line(
        frame,
        Point::new(0, middle),
        Point::new(HISTOGRAM_WIDTH, middle),
        gray,
        1,
        LINE_AA,
        0,
    )?;

    let last = trace.len().saturating_sub(1).max(1);
    let points: Vector<Point> = trace
        .iter()
        .enumerate()
        .map(|(i, level)| Point::new(trace_x(i, last), middle - to_pixel(level * amplitude)))
        .collect();
    let lines: Vector<Vector<Point>> = std::iter::once(points).collect();

    polylines(
        frame,
        &lines,
        false,
        Scalar::new(80.0, 255.0, 80.0, 0.0),
        2,
        LINE_AA,
        0,
    )
}

/// Returns the x pixel of trace sample `index`, where sample `last` is at the right edge.
fn trace_x(index: usize, last: usize) -> i32 {
    let share = pulse_count(index) / pulse_count(last);

    to_pixel(share * f64::from(HISTOGRAM_WIDTH))
}

/// Converts a trace sample count to `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "the trace holds at most 300 samples, so f64 holds the count exactly"
)]
fn pulse_count(count: usize) -> f64 {
    count as f64
}

/// Rounds `value` to a whole pixel.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the values are pixel positions within the frame, so they fit in i32"
)]
fn to_pixel(value: f64) -> i32 {
    value.round() as i32
}

/// Tints `face` in `frame` red, with a strength that follows the pulse `level` from -1 to 1.
///
/// Only the positive half of the pulse adds tint, so the face flushes with each beat.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when the tint cannot be blended.
fn draw_pulse_tint(frame: &mut Mat, face: Rect, level: f64) -> Result<(), opencv::Error> {
    let strength = PULSE_TINT_STRENGTH * level.clamp(0.0, 1.0);
    let Some(region) = skin::clip(face, frame.size()?).filter(|_| strength > 0.0) else {
        return Ok(());
    };

    let mut face_pixels = Mat::roi_mut(frame, region)?;
    let tint =
        Mat::new_size_with_default(region.size(), CV_8UC3, Scalar::new(0.0, 0.0, 255.0, 0.0))?;
    let mut blended = Mat::default();
    add_weighted(
        &face_pixels,
        1.0 - strength,
        &tint,
        strength,
        0.0,
        &mut blended,
        -1,
    )?;

    blended.copy_to(&mut face_pixels)
}

/// Formats `reading` as a heart rate line and an HRV line. Unknown values show as `--`.
fn reading_lines(reading: Reading) -> [String; 2] {
    let bpm = reading
        .bpm
        .map_or_else(|| "--".to_owned(), |bpm| format!("{bpm:.0}"));
    let peak = reading
        .peak_bpm
        .map_or_else(|| "--".to_owned(), |bpm| format!("{bpm:.0}"));
    let rmssd = reading
        .rmssd_ms
        .map_or_else(|| "--".to_owned(), |ms| format!("{ms:.0} ms"));

    [
        format!("BPM {bpm}  peak {peak}  conf {:.2}", reading.confidence),
        format!("RMSSD {rmssd} (experimental)"),
    ]
}

/// Draws the outline of `face` on `frame` in `color`, 2 pixels wide.
///
/// # Errors
///
/// Returns an [`opencv::Error`] when the outline cannot be drawn.
fn draw_box_around_face(frame: &mut Mat, face: Rect, color: &Scalar) -> Result<(), opencv::Error> {
    const THICKNESS: i32 = 2;
    const LINE_TYPE: i32 = 8;
    const SHIFT: i32 = 0;

    rectangle(frame, face, color.clone(), THICKNESS, LINE_TYPE, SHIFT)?;
    Ok(())
}
