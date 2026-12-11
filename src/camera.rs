//! Camera capture on a background thread.

use crate::fps_counter::FpsCounter;
use crate::frame::Frame;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};
use nokhwa::{Camera, NokhwaError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvError, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

/// Captures frames from one camera on a background thread and keeps the newest one.
pub struct CameraCapture {
    /// Set to `true` to stop the capture thread.
    cancellation: Arc<AtomicBool>,
    /// The capture thread. `None` after it was joined.
    handle: Option<JoinHandle<Result<(), ThreadError>>>,
    /// The newest frame that nobody took yet.
    frame: Arc<Mutex<Option<Arc<Frame>>>>,
}

impl CameraCapture {
    /// Requested frame width in pixels. The camera can select a different size.
    const CAPTURE_WIDTH: u32 = 640;
    /// Requested frame height in pixels.
    const CAPTURE_HEIGHT: u32 = 480;
    /// Requested frame rate. In low light many cameras deliver fewer frames.
    const IDEAL_FPS: u32 = 30;

    /// Opens camera `index` and starts the capture thread.
    ///
    /// The thread sends one [`FrameNotification`] to `notify` for each new frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the camera cannot be opened.
    pub fn try_new_from_index(
        index: CameraIndex,
        notify: SyncSender<FrameNotification>,
    ) -> Result<Self, CameraError> {
        nokhwa::nokhwa_initialize(|_| {});

        let cancellation = Arc::new(AtomicBool::new(false));
        let frame = Arc::new(Mutex::new(None));
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel(0);
        let handle = thread::spawn({
            let cancellation = Arc::clone(&cancellation);
            let frame = Arc::clone(&frame);
            move || run_thread(index, &init_tx, &cancellation, &frame, &notify)
        });

        let opened = init_rx.recv()?;
        let mut capture = Self {
            cancellation,
            handle: Some(handle),
            frame,
        };
        if let Err(e) = opened {
            capture.handle = None;
            return Err(CameraError::Open(e));
        }

        Ok(capture)
    }

    /// Takes the newest frame, or returns `None` if there is no new frame.
    pub fn frame(&self) -> Option<Arc<Frame>> {
        lock(&self.frame).take()
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        self.cancellation.store(true, Ordering::Release);
        if let Some(Ok(Err(e))) = self.handle.take().map(JoinHandle::join) {
            eprintln!("Camera capture stopped: {e}");
        }
    }
}

/// Opens the camera, reports the result on `init`, then captures until `cancellation` is set.
fn run_thread(
    index: CameraIndex,
    init: &SyncSender<Result<(), NokhwaError>>,
    cancellation: &AtomicBool,
    target: &Mutex<Option<Arc<Frame>>>,
    notify: &SyncSender<FrameNotification>,
) -> Result<(), ThreadError> {
    let mut camera = match open(index) {
        Ok(camera) => {
            init.send(Ok(())).ok();
            camera
        }
        Err(e) => {
            init.send(Err(e)).ok();
            return Ok(());
        }
    };

    let mut fps = FpsCounter::new();
    let result = loop {
        if cancellation.load(Ordering::Acquire) {
            break Ok(());
        }

        match capture(&mut camera) {
            Ok(frame) => *lock(target) = Some(Arc::new(frame)),
            Err(e) => break Err(e),
        }

        #[expect(
            clippy::cast_possible_truncation,
            reason = "frame rates are below 1000, so f32 shows them exactly enough"
        )]
        let fps = fps.tick() as f32;
        notify.try_send(FrameNotification::NewFrame { fps }).ok();
    };

    notify.try_send(FrameNotification::Stopped).ok();
    result
}

/// Opens camera `index` with the format closest to 640 × 480 MJPEG at 30 fps.
fn open(index: CameraIndex) -> Result<Camera, NokhwaError> {
    let format = CameraFormat::new(
        Resolution::new(CameraCapture::CAPTURE_WIDTH, CameraCapture::CAPTURE_HEIGHT),
        FrameFormat::MJPEG,
        CameraCapture::IDEAL_FPS,
    );
    let requested = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(format));
    let mut camera = Camera::new(index, requested)?;
    camera.open_stream()?;

    Ok(camera)
}

/// Waits for the next camera frame and decodes it to RGB.
fn capture(camera: &mut Camera) -> Result<Frame, ThreadError> {
    let buffer = camera.frame().map_err(ThreadError::Capture)?;
    let image = buffer
        .decode_image::<RgbFormat>()
        .map_err(ThreadError::Decode)?;
    let (width, height) = image.dimensions();

    Frame::new(
        usize::try_from(width).map_err(|_| ThreadError::FrameSize)?,
        usize::try_from(height).map_err(|_| ThreadError::FrameSize)?,
        image.into_raw(),
    )
    .ok_or(ThreadError::FrameSize)
}

/// Locks `mutex` and also accepts a poisoned lock.
///
/// The shared value is a plain frame slot that each write replaces in full.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A message from the capture thread.
pub enum FrameNotification {
    /// A new frame is ready. `fps` is the capture rate over the last second.
    NewFrame {
        /// Frames per second over the last second.
        fps: f32,
    },
    /// The capture thread stopped.
    Stopped,
}

/// An error that prevents capture from starting.
#[derive(Debug, thiserror::Error)]
pub enum CameraError {
    /// The camera cannot be opened.
    #[error("cannot open the camera: {0}")]
    Open(NokhwaError),
    /// The capture thread stopped before it reported a result.
    #[error("the capture thread stopped during start-up")]
    ThreadStopped(#[from] RecvError),
}

/// An error that stops the capture thread.
#[derive(Debug, thiserror::Error)]
enum ThreadError {
    /// The camera did not deliver a frame.
    #[error("cannot read a frame: {0}")]
    Capture(NokhwaError),
    /// The frame cannot be decoded to RGB.
    #[error("cannot decode a frame: {0}")]
    Decode(NokhwaError),
    /// The decoded frame has an unexpected size.
    #[error("the decoded frame has an unexpected size")]
    FrameSize,
}
