//! Small statistics helpers for sample windows.

/// Converts a sample count to `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts stay far below 2^53, so the conversion is exact"
)]
pub fn count_as_f64(count: usize) -> f64 {
    count as f64
}

/// Returns the arithmetic mean of `values`, or 0 for an empty slice.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    values.iter().sum::<f64>() / count_as_f64(values.len())
}

/// Returns the population standard deviation of `values`, or 0 for an empty slice.
pub fn std_dev(values: &[f64]) -> f64 {
    let center = mean(values);
    let squares: Vec<f64> = values.iter().map(|v| (v - center).powi(2)).collect();

    mean(&squares).sqrt()
}
