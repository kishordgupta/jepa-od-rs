//! Outlier detection with Joint-Embedding Predictive Architectures (JEPA).
//!
//! A JEPA learns by predicting the representation of a hidden part of an input
//! from the visible part. The detectors score a sample by how badly that
//! prediction fails ([`Score::Pred`]) and by how far its embeddings lie from
//! those of the training data ([`Score::Embed`]).
//!
//! | detector | data |
//! |---|---|
//! | [`TsJepaOd`] | univariate and multivariate time series, one score per timestamp, 51 [JEPA versions](Variant) |
//! | [`JepaOd`] | rows of features |
//! | [`TJepaOd`] | rows of features, trained with the recipe of T-JEPA |
//!
//! All of them implement the [`Detector`] trait of
//! [pyod-rs](https://docs.rs/pyod-rs), so they work wherever a detector of that
//! crate does. [`metrics`] has the evaluation measures of the TSB-AD benchmark.
//!
//! This is a port of the Python package
//! [jepa-od](https://github.com/kishordgupta/jepa-od). It draws the same random
//! numbers as PyTorch and NumPy, so the same options and the same
//! `random_state` give the same scores up to rounding; see the README for the
//! exceptions.
//!
//! To try the time-series detector without an installation, the
//! [demo page](https://kishordgupta.github.io/jepa-od-js/) of the JavaScript
//! port [jepa-od-js](https://github.com/kishordgupta/jepa-od-js) finds anomalies
//! in a CSV file in the browser.
//!
//! # Example
//!
//! ```
//! use jepa_od_rs::{Detector, Score, TsJepaConfig, TsJepaOd};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // one row per timestamp, one column per channel
//! let train: Vec<Vec<f64>> = (0..500)
//!     .map(|t| vec![(0.2 * t as f64).sin(), (0.05 * t as f64).cos()])
//!     .collect();
//!
//! let mut detector = TsJepaOd::new(TsJepaConfig {
//!     window_size: 40,
//!     patch_len: 5,
//!     epochs: 2,
//!     score: Score::Combined,
//!     ..TsJepaConfig::default()
//! });
//! detector.fit(&train)?;
//!
//! let scores = detector.decision_function(&train)?; // higher = more abnormal
//! let labels = detector.predict(&train)?; // 1 above the fitted threshold
//! # assert_eq!((scores.len(), labels.len()), (500, 500));
//!
//! // a stored detector gives the same scores
//! let bytes = detector.to_bytes()?;
//! assert_eq!(TsJepaOd::from_bytes(&bytes)?.decision_function(&train)?, scores);
//! # Ok(())
//! # }
//! ```
//!
//! # Features
//!
//! - `cli`: the command-line program `jepa-od`.

#![cfg_attr(test, allow(clippy::unwrap_used))]

mod config;
mod detectors;
mod linalg;
mod masks;
pub mod metrics;
mod mixture;
mod nn;
mod persist;
mod regs;
mod rng;
mod train;
mod variants;

pub use config::{Aggregation, Criterion, ParamValue, Progress, Score, TargetMode, Variant};
pub use detectors::{Embeddings, JepaConfig, JepaOd, TJepaConfig, TJepaOd, TsJepaConfig, TsJepaOd};
pub use masks::MaskMode;
pub use persist::{AnyDetector, ModelError};
pub use pyod_rs::{Detector, OdError, ProbaMethod};

/// The example of the README has to compile.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
