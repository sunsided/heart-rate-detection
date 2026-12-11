//! Spectral peak search inside the pulse band.

use std::ops::Range;

/// Number of bins on each side of the peak that count as peak power.
///
/// Two bins cover the main lobe of the Hann window.
const PEAK_HALF_WIDTH: usize = 2;

/// The strongest frequency in the pulse band of one spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    /// Refined peak frequency in hertz.
    pub frequency_hz: f64,
    /// Share of band power in the main lobe of the peak, from 0 to 1.
    ///
    /// The value is 0 when the peak is on the band edge, because the true peak
    /// can then be outside the band.
    pub confidence: f64,
}

/// Finds the strongest bin in `band` and refines its frequency.
///
/// `magnitudes` and `freqs` have one value per bin, with equal bin spacing.
/// Returns `None` when `band` is empty or out of range, or when it has no energy.
pub fn find(magnitudes: &[f64], freqs: &[f64], band: Range<usize>) -> Option<Peak> {
    let in_band = magnitudes.get(band.clone())?;
    let (offset, _) = in_band
        .iter()
        .enumerate()
        .filter(|(_, m)| m.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))?;

    let total_power: f64 = in_band.iter().map(|m| m * m).sum();
    if !total_power.is_finite() || total_power <= 0.0 {
        return None;
    }

    let index = band.start + offset;
    let confidence = if is_band_edge(index, &band) {
        0.0
    } else {
        peak_power(in_band, offset) / total_power
    };
    let frequency_hz = refine_frequency(magnitudes, freqs, index)?;

    Some(Peak {
        frequency_hz,
        confidence,
    })
}

/// Tells if `index` is the first or the last bin of `band`.
fn is_band_edge(index: usize, band: &Range<usize>) -> bool {
    index == band.start || index + 1 == band.end
}

/// Returns the power of the bins within [`PEAK_HALF_WIDTH`] of `offset`.
fn peak_power(in_band: &[f64], offset: usize) -> f64 {
    let start = offset.saturating_sub(PEAK_HALF_WIDTH);
    let end = offset
        .saturating_add(PEAK_HALF_WIDTH + 1)
        .min(in_band.len());

    in_band
        .get(start..end)
        .map_or(0.0, |lobe| lobe.iter().map(|m| m * m).sum())
}

/// Moves the peak frequency to the vertex of a parabola through three log magnitudes.
///
/// The parabola goes through the peak bin and its two neighbors. Log magnitudes
/// give a better fit than linear magnitudes for a Hann window. Without two
/// neighbors, the bin frequency stays as it is.
fn refine_frequency(magnitudes: &[f64], freqs: &[f64], index: usize) -> Option<f64> {
    let center = *freqs.get(index)?;
    let left = index.checked_sub(1).and_then(|i| magnitudes.get(i));
    let right = magnitudes.get(index + 1);
    let spacing = freqs.get(index + 1).map(|next| next - center);

    let (Some(&left), Some(&mid), Some(&right), Some(spacing)) =
        (left, magnitudes.get(index), right, spacing)
    else {
        return Some(center);
    };

    let [l, m, r] = [left, mid, right].map(|v| v.max(f64::MIN_POSITIVE).ln());
    let denominator = l - 2.0 * m + r;
    let delta = if denominator.abs() > f64::EPSILON {
        (0.5 * (l - r) / denominator).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    Some(center + delta * spacing)
}
