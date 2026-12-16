//! Data shared by the integration tests.
#![allow(dead_code)]

use jepa_od_rs::{JepaConfig, TJepaConfig, TsJepaConfig};
use safetensors::{Dtype, SafeTensors};

/// Reference values made by `scripts/make_parity_fixtures.py`.
pub struct Fixture(Vec<u8>);

impl Fixture {
    pub fn open(name: &str) -> Self {
        let path = format!(
            "{}/tests/fixtures/{name}.safetensors",
            env!("CARGO_MANIFEST_DIR")
        );
        Fixture(std::fs::read(path).unwrap())
    }

    fn tensor(&self, name: &str) -> (Vec<f64>, Vec<usize>) {
        let all = SafeTensors::deserialize(&self.0).unwrap();
        let t = all.tensor(name).unwrap();
        let values = match t.dtype() {
            Dtype::F64 => t
                .data()
                .as_chunks()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
            Dtype::F32 => t
                .data()
                .as_chunks()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            other => panic!("{name} is {other:?}"),
        };
        (values, t.shape().to_vec())
    }

    pub fn values(&self, name: &str) -> Vec<f64> {
        self.tensor(name).0
    }

    pub fn rows(&self, name: &str) -> Vec<Vec<f64>> {
        let (values, shape) = self.tensor(name);
        values.chunks(shape[1]).map(<[f64]>::to_vec).collect()
    }
}

/// Largest difference in units of the standard deviation of the reference.
/// Reference values that are NaN do not count, but there must be others.
pub fn deviation(got: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let pairs: Vec<(f64, f64)> = got
        .iter()
        .copied()
        .zip(reference.iter().copied())
        .filter(|p| !p.1.is_nan())
        .collect();
    assert!(
        pairs.len() > reference.len() / 4,
        "too few reference values"
    );
    let n = pairs.len() as f64;
    let mean = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let std = (pairs.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>() / n).sqrt();
    assert!(std > 0.0, "the reference is constant");
    pairs.iter().map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / std
}

/// The small detectors of the fixtures.
pub fn small_ts() -> TsJepaConfig {
    TsJepaConfig {
        window_size: 40,
        patch_len: 5,
        d_model: 16,
        n_heads: 2,
        batch_size: 32,
        sigreg_slices: 32,
        ..TsJepaConfig::default()
    }
}

pub fn small_jepa() -> JepaConfig {
    JepaConfig {
        d_model: 16,
        n_heads: 2,
        batch_size: 32,
        epochs: 3,
        ..JepaConfig::default()
    }
}

pub fn small_tjepa() -> TJepaConfig {
    TJepaConfig {
        d_model: 16,
        n_heads: 2,
        n_layers: 2,
        batch_size: 32,
        epochs: 3,
        ..TJepaConfig::default()
    }
}

/// Two channels of sines.
pub fn series(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|t| t as f64)
        .map(|t| {
            vec![
                (0.25 * t).sin() + 0.1 * (1.7 * t).sin(),
                1.0 + 2.0 * (0.1 * t).cos(),
            ]
        })
        .collect()
}

/// Five features, two of them functions of the others.
pub fn table(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| i as f64)
        .map(|i| ((0.7 * i).sin(), (1.3 * i).cos(), (2.9 * i).sin()))
        .map(|(a, b, c)| vec![a, b, c, a + b, b - 2.0 * c])
        .collect()
}
