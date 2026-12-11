# Remote Photoplethysmography (rPPG) / Heart Rate Monitoring through Color Channel Analysis

An experiment in measuring heart beat rates by observing color channel variations over time.

The heart rate (BPM) works on a live camera. Heart rate variability (RMSSD) is shown but
not usable yet, see [#6](https://github.com/sunsided/heart-rate-detection/issues/6).

![Live view: face box, skin regions, heart rate overlay and the pulse-band spectrogram](images/screenshot.png)

## Usage

```shell
cargo run --release -- --list   # show available cameras and their indices
cargo run --release -- 2        # use camera 2 (defaults to 0)
cargo run --release -- 2 --record pulse.csv   # also write the skin color of each frame
```

Use `--release`: face detection takes about 30 ms per frame there, and several times
longer in a debug build, which makes the face box lag behind.

The recording has one row per camera frame: time in seconds, mean skin color
(`r`, `g`, `b` from 0 to 1, empty without a face) and `face` (1 or 0). It is the raw
input of the pulse pipeline, for offline analysis.

The program is pure Rust: no OpenCV or other system libraries beyond the camera
and graphics drivers. The window is built with [egui](https://github.com/emilk/egui).

The window shows:

- **Camera view:** the face box (green while the detection is fresh, amber while the
  tracker only estimates it), the eye points and the three skin regions used for
  sampling (forehead and the cheeks below the eyes, yellow).
- **Heart rate panel** (right):
  - `BPM`: the heart rate. It appears after about 14 seconds and stays `--` while the
    spectral peak is weak.
  - `confidence`: the share of band power in the strongest peak (0 to 1). A BPM is
    only accepted at 0.5 or more.
  - `RMSSD`: heart rate variability. Experimental, see below.
  - The capture rate. It turns amber below 25 fps, which usually means the scene is
    too dark for a reliable reading.
- **Pulse wave** (bottom): the last 10 seconds of the filtered pulse. Like an ECG
  trace, but it is the blood volume pulse (PPG), so each beat is a smooth wave, not a
  sharp spike.
- **Spectrum** (bottom): the 0.7–4 Hz pulse band over the last 30 seconds, with BPM
  labels. A white mark on the right edge shows the current heart rate.

The screenshot above is from the earlier OpenCV version.

Press `p` to toggle the pulse view: the face flushes red with each heartbeat. The
tint follows the filtered pulse signal scaled to its recent strength, so it shows
the rhythm clearly, but it lags the real pulse by about 1.6 seconds (the POS window).
Press `Esc` to quit.

### How it works

Faces and eye positions come from [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(MIT license, see `models/face_detection_yunet.LICENSE`), run in pure Rust with
[tract](https://github.com/sonos/tract). The skin regions are placed relative to the
eyes, so they fit any face size and camera framing. Constant-velocity Kalman filters
([minikalman](https://crates.io/crates/minikalman)) carry the face box and the eyes
from one detection to the next.

The mean skin color is sampled at 30 Hz and run through the POS algorithm
(Wang et al., 2017), which cancels changes in brightness and keeps the color change
caused by the pulse. The result is band-passed to 0.7–4 Hz and analyzed with a
10-second STFT. The strongest spectral peak, refined with parabolic interpolation and
median-filtered over 5 seconds, gives the BPM.

RMSSD comes from individual peaks of the filtered signal. Each beat time can be off by
up to one 33 ms sample, which is as large as typical adult RMSSD values, so treat the
number as experimental.

## Interbeat Interval (IBI) and Heart Rate Variability (HRV)

> The interbeat interval, also known as the heart rate or pulse, refers to the time between successive heartbeats.
> It is typically measured in beats per minute (bpm). The heart rate can vary depending on factors such as age,
> physical activity, emotional state, and overall health. Here are some typical interbeat intervals for
> different age groups:

> Heart Rate Variability (HRV) is the variation in time between successive heartbeats. It is an essential measure
> of the autonomic nervous system's activity and overall cardiac health. HRV is typically assessed by analyzing
> the time intervals between R-peaks (R-R intervals) in an electrocardiogram (ECG) or heart rate data.
> HRV can be quantified in various ways, and different metrics may be used to assess it. One common metric is the
> standard deviation of normal R-R intervals (SDNN).

1. Newborns (0–1 month):
   * Interbeat Interval: 600–375 ms
   * Frequency: 1.67–2.67 Hz (100–160 bpm)
   * Variability: 50–100 ms
2. Infants (1–12 months):
   * Interbeat Interval: 666–375 ms
   * Frequency: 1.5–2.67 Hz (90–160 bpm)
   * Variability: 80–120 ms
3. Toddlers (1–2 years):
   * Interbeat Interval: 750–462 ms
   * Frequency: 1.33–2.17 Hz (80–130 bpm)
   * Variability: 70–110 ms
4. Preschoolers (3–5 years):
   * Interbeat Interval: 750–500 ms
   * Frequency: 1.33–2 Hz (80–120 bpm)
   * Variability: 70–100 ms
5. Children (6–12 years):
   * Interbeat Interval: 857–545 ms
   * Frequency: 1.17–1.83 Hz (70–110 bpm)
   * Variability: 70–100 ms
6. Adolescents (13–19 years):
   * Interbeat Interval: 1000–600 ms
   * Frequency: 1–1.67 Hz (60–100 bpm)
   * Variability: 60–100 ms
7. Adults (20 years and older):
   * Interbeat Interval: 1000–600 ms
   * Frequency: 1–1.67 Hz (60–100 bpm)
   * Variability: 20–70 ms
