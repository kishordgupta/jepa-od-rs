//! The three detectors.

mod tabular;
mod time_series;

pub use tabular::{JepaConfig, JepaOd, TJepaConfig, TJepaOd};
pub use time_series::{TsJepaConfig, TsJepaOd};
pub(crate) use {
    tabular::TabularFitted,
    time_series::{TsFitted, WindowStats},
};

use crate::config::{invalid, Result};
use pyod_rs::base::{check_array, check_contamination, FitState};
use pyod_rs::Matrix;
use serde::{Deserialize, Serialize};

/// Embeddings of the tokens of several rows or windows.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    /// All values, the last dimension varying fastest.
    pub values: Vec<f32>,
    /// Rows, tokens per row, and width of an embedding.
    pub shape: [usize; 3],
}

impl Embeddings {
    /// The embedding of token `token` of row `row`.
    ///
    /// # Panics
    ///
    /// If an index is out of range.
    pub fn token(&self, row: usize, token: usize) -> &[f32] {
        let [rows, tokens, dim] = self.shape;
        assert!(
            row < rows && token < tokens,
            "token ({row}, {token}) out of range"
        );
        let start = (row * tokens + token) * dim;
        &self.values[start..start + dim]
    }
}

/// Mean and standard deviation of a score on the training data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct Scale {
    pub mean: f64,
    pub std: f64,
}

impl Scale {
    pub fn of(values: impl Iterator<Item = f64> + Clone) -> Self {
        let n = values.clone().count().max(1) as f64;
        let mean = values.clone().sum::<f64>() / n;
        let var = values.map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        Scale {
            mean,
            std: var.sqrt().max(1e-8),
        }
    }

    pub fn apply(&self, v: f64) -> f64 {
        (v - self.mean) / self.std
    }
}

/// Column means and standard deviations of the training data.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Standardiser {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl Standardiser {
    pub fn fit(x: &Matrix) -> Self {
        let d = x[0].len();
        let scales = (0..d).map(|j| {
            let n = x.len() as f64;
            let mean = x.iter().map(|r| r[j]).sum::<f64>() / n;
            let var = x.iter().map(|r| (r[j] - mean).powi(2)).sum::<f64>() / n;
            (mean, var.sqrt() + 1e-8)
        });
        let (mean, std) = scales.unzip();
        Standardiser { mean, std }
    }

    /// One that changes nothing.
    pub fn identity(d: usize) -> Self {
        Standardiser {
            mean: vec![0.0; d],
            std: vec![1.0; d],
        }
    }

    /// The standardised values of all rows, one row after the other.
    pub fn apply(&self, x: &Matrix) -> Vec<f32> {
        let columns = || self.mean.iter().zip(&self.std);
        x.iter()
            .flat_map(|r| {
                r.iter()
                    .zip(columns())
                    .map(|(v, (m, s))| ((v - m) / s) as f32)
            })
            .collect()
    }
}

/// Number of columns of a matrix of finite values.
pub(crate) fn check_input(x: &Matrix) -> Result<usize> {
    let d = check_array(x)?;
    for (i, row) in x.iter().enumerate() {
        if let Some(j) = row.iter().position(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "the input holds {} in row {i}, column {j}",
                row[j]
            )));
        }
    }
    Ok(d)
}

/// Checks of the options that all detectors have.
pub(crate) fn check_training(
    contamination: f64,
    lr: f64,
    dropout: f64,
    clip: Option<f64>,
) -> Result<()> {
    use crate::config::check_range;
    check_contamination(contamination)?;
    check_range("lr", lr, lr > 0.0, "positive")?;
    check_range(
        "dropout",
        dropout,
        (0.0..1.0).contains(&dropout),
        "in [0, 1)",
    )?;
    if let Some(c) = clip {
        check_range("grad_clip", c, c > 0.0, "positive, or None")?;
    }
    Ok(())
}

/// Threshold, labels and moments of the training scores. `scored` marks the
/// samples that have a score of their own; the others get the threshold.
pub(crate) fn fit_state(scores: Vec<f64>, scored: &[bool], contamination: f64) -> FitState {
    let valid: Vec<f64> = scores
        .iter()
        .zip(scored)
        .filter(|(_, s)| **s)
        .map(|(v, _)| *v)
        .collect();
    let mut state = FitState::from_contamination(valid, contamination);
    let threshold = state.threshold;
    state.decision_scores = fill(scores, scored, threshold);
    state.labels = state
        .decision_scores
        .iter()
        .map(|s| u8::from(*s > threshold))
        .collect();
    state
}

pub(crate) fn fill(mut scores: Vec<f64>, scored: &[bool], value: f64) -> Vec<f64> {
    for (s, ok) in scores.iter_mut().zip(scored) {
        if !ok {
            *s = value;
        }
    }
    scores
}
