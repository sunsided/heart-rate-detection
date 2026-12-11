//! Heart rate detection from a webcam with remote photoplethysmography.

mod app;
mod camera;
mod face_detector;
mod face_tracker;
mod fps_counter;
mod frame;
mod geometry;
mod pulse;
mod recorder;
mod sample_spectrogram;
mod skin;
mod spectrogram_view;
mod worker;
mod yunet;

use crate::app::App;
use crate::camera::CameraCapture;
use crate::face_detector::FaceDetector;
use crate::recorder::Recorder;
use crate::worker::Worker;
use eframe::egui;
use nokhwa::utils::{ApiBackend, CameraIndex};
use std::path::{Path, PathBuf};
use std::sync;

/// The `YuNet` face detection model, relative to the working directory.
const FACE_MODEL_FILE: &str = "models/face_detection_yunet_2023mar.onnx";

fn main() {
    let Some(index) = camera_index_from_args() else {
        return;
    };

    let record_path = record_path_from_args();
    let recorder = record_path
        .as_deref()
        .map(|path| match Recorder::create(path) {
            Ok(recorder) => recorder,
            Err(e) => exit_with(&format!("Cannot create {}: {e}", path.display())),
        });

    let detector = FaceDetector::new(Path::new(FACE_MODEL_FILE)).unwrap_or_else(|e| {
        exit_with(&format!(
            "Cannot load the face model {FACE_MODEL_FILE}: {e}"
        ))
    });

    let (notify_sender, notifications) = sync::mpsc::sync_channel(1);
    let camera = CameraCapture::try_new_from_index(index, notify_sender)
        .unwrap_or_else(|e| exit_with(&format!("Cannot start the camera: {e}")));

    let worker = Worker {
        camera,
        notifications,
        detector,
        recorder,
    };
    let recording = record_path.map(|path| path.display().to_string());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Heart rate")
            .with_inner_size([1120.0, 780.0]),
        ..Default::default()
    };

    let result = eframe::run_native(
        "heart-rate-detection",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            let ctx = cc.egui_ctx.clone();
            let shared = worker.spawn(move || ctx.request_repaint());
            Ok(Box::new(App::new(shared, recording)))
        }),
    );

    if let Err(e) = result {
        exit_with(&format!("Cannot open the window: {e}"));
    }
}

/// Prints `message` to standard error and stops the program with exit code 1.
fn exit_with(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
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
