//! Recording of the per-frame skin color to a CSV file, for offline analysis.

use std::fs::File;
use std::io::{self, LineWriter, Write};
use std::path::Path;
use std::time::Instant;

/// Writes one CSV row per camera frame: time, skin color and face presence.
///
/// The columns are `t_s` (seconds since the start), `r`, `g`, `b` (mean skin
/// color from 0 to 1, empty without a face) and `face` (1 or 0).
pub struct Recorder {
    /// The output file, flushed after each row so that a killed program keeps its data.
    out: LineWriter<File>,
    /// Time of the first row.
    start: Instant,
}

impl Recorder {
    /// Creates the file at `path` and writes the header row.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be created or written.
    pub fn create(path: &Path) -> io::Result<Self> {
        let mut out = LineWriter::new(File::create(path)?);
        writeln!(out, "t_s,r,g,b,face")?;

        Ok(Self {
            out,
            start: Instant::now(),
        })
    }

    /// Writes the row for one frame. `rgb` is `None` when no face was found.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written.
    pub fn write(&mut self, rgb: Option<[f64; 3]>) -> io::Result<()> {
        let t_s = self.start.elapsed().as_secs_f64();
        match rgb {
            Some([r, g, b]) => writeln!(self.out, "{t_s:.4},{r:.6},{g:.6},{b:.6},1"),
            None => writeln!(self.out, "{t_s:.4},,,,0"),
        }
    }
}
