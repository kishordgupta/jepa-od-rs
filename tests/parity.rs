//! The scores of the Python package, reproduced from the same seed.
//!
//! The references were made by `scripts/make_parity_fixtures.py`, which fits the
//! detectors of jepa-od with the options used here.
#![allow(clippy::unwrap_used)]

mod common;

use common::{deviation, small_jepa, small_tjepa, small_ts, Fixture};
use jepa_od_rs::metrics::{acf_window, ts_metrics, Metric};
use jepa_od_rs::{
    Aggregation, Criterion, Detector, JepaConfig, JepaOd, MaskMode, Score, TJepaConfig, TJepaOd,
    TargetMode, TsJepaConfig, TsJepaOd, Variant,
};

/// Rounding alone, without training.
const UNTRAINED: f64 = 1e-4;
/// Rounding that went through nine training steps.
const TRAINED: f64 = 1e-3;

/// How close a trained version can come.
fn tolerance(v: Variant) -> f64 {
    match v {
        // A bias in front of a batch normalisation has no gradient but its
        // rounding error, which Adam scales to full steps. The Python package
        // differs as much from itself on another machine.
        Variant::LeNepa | Variant::Sadl | Variant::CfJepa => 0.2,
        // the mixture starts from another k-means than scikit-learn's
        Variant::GmmJepa => 1.5,
        _ => TRAINED,
    }
}

fn check_versions(epochs: usize, tolerance: impl Fn(Variant) -> f64) {
    let f = Fixture::open("time_series");
    let (train, test) = (f.rows("train"), f.rows("test"));
    let mut wrong = Vec::new();
    for (name, variant) in Variant::ALL {
        let mut d = TsJepaOd::new(TsJepaConfig {
            variant: *variant,
            epochs,
            score: Score::Multiscale,
            ..small_ts()
        });
        d.fit(&train).unwrap();
        let limit = tolerance(*variant);
        let threshold = f.values(&format!("{name}/{epochs}/threshold"))[0];
        let multiscale = f.values(&format!("{name}/{epochs}/multiscale"));
        let spread = multiscale.iter().copied().fold(0.0, f64::max).abs();
        if (d.threshold().unwrap() - threshold).abs() > limit * spread.max(1.0) {
            wrong.push(format!(
                "{name}: threshold {} instead of {threshold}",
                d.threshold().unwrap()
            ));
        }
        for (s, score) in Score::ALL {
            d.set_score(score).unwrap();
            let got = d.decision_function(&test).unwrap();
            let off = deviation(&got, &f.values(&format!("{name}/{epochs}/{s}")));
            if off > limit {
                wrong.push(format!("{name}, score {s}: off by {off:.1e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn untrained_versions() {
    check_versions(0, |_| UNTRAINED);
}

#[test]
fn trained_versions() {
    check_versions(3, tolerance);
}

/// The references of the trained versions are not those of the untrained ones:
/// the test above looks at the effect of training.
#[test]
fn training_changes_the_references() {
    let f = Fixture::open("time_series");
    for (name, _) in Variant::ALL {
        let (before, after) = (
            f.values(&format!("{name}/0/pred")),
            f.values(&format!("{name}/3/pred")),
        );
        assert!(deviation(&before, &after) > 0.01, "{name}");
    }
}

#[test]
fn time_series_options() {
    let f = Fixture::open("time_series");
    let (train, test) = (f.rows("train"), f.rows("test"));
    let base = || TsJepaConfig {
        epochs: 2,
        score: Score::Combined,
        ..small_ts()
    };
    let cases = [
        (
            "random",
            TsJepaConfig {
                mask_mode: MaskMode::Random,
                mask_ratio: 0.5,
                n_mask_samples: Some(5),
                ..base()
            },
        ),
        (
            "forecast",
            TsJepaConfig {
                mask_mode: MaskMode::Forecast,
                ..base()
            },
        ),
        (
            "mixed",
            TsJepaConfig {
                mask_mode: MaskMode::Mixed,
                n_mask_samples: Some(3),
                score_aggregation: Aggregation::Max,
                ..base()
            },
        ),
        (
            "recon",
            TsJepaConfig {
                recon_weight: 0.5,
                encoder_norm: Some(true),
                step: 3,
                ..base()
            },
        ),
        (
            "dropout",
            TsJepaConfig {
                dropout: 0.2,
                max_train_windows: 70,
                train_step: Some(1),
                ..base()
            },
        ),
        (
            "ema",
            TsJepaConfig {
                variant: Variant::IJepa,
                ema_momentum: Some(0.9),
                recon_weight: 0.1,
                random_state: 7,
                ..base()
            },
        ),
        (
            "params",
            TsJepaConfig {
                variant: Variant::VicReg,
                variant_params: [("cov_weight".to_string(), 5.0.into())].into(),
                grad_clip: None,
                ..base()
            },
        ),
    ];
    for (name, config) in cases {
        let mut d = TsJepaOd::new(config);
        d.fit(&train).unwrap();
        let got = d.decision_function(&test).unwrap();
        let off = deviation(&got, &f.values(&format!("option/{name}")));
        assert!(off < TRAINED, "{name}: off by {off:.1e}");
    }
}

/// Compare all scores, the training scores and the threshold of a detector.
macro_rules! check_rows {
    ($f:ident, $name:expr, $detector:expr) => {{
        let (name, mut d) = ($name, $detector);
        d.fit(&$f.rows("train")).unwrap();
        let test = $f.rows("test");
        let off = deviation(
            d.decision_scores().unwrap(),
            &$f.values(&format!("{name}/train")),
        );
        assert!(off < TRAINED, "{name}, training scores: off by {off:.1e}");
        let threshold = $f.values(&format!("{name}/threshold"))[0];
        assert!(
            (d.threshold().unwrap() - threshold).abs() < TRAINED,
            "{name}: threshold"
        );
        for (s, score) in &Score::ALL[..3] {
            d.set_score(*score).unwrap();
            let got = d.decision_function(&test).unwrap();
            let off = deviation(&got, &$f.values(&format!("{name}/{s}")));
            assert!(off < TRAINED, "{name}, score {s}: off by {off:.1e}");
        }
    }};
}

#[test]
fn tabular_detector() {
    let f = Fixture::open("tabular");
    for (name, config) in [
        (
            "jepa/0",
            JepaConfig {
                epochs: 0,
                ..small_jepa()
            },
        ),
        ("jepa/3", small_jepa()),
        (
            "jepa/ema",
            JepaConfig {
                target_mode: TargetMode::Ema,
                criterion: Criterion::Mae,
                ..small_jepa()
            },
        ),
        (
            "jepa/grouped",
            JepaConfig {
                max_tokens: 4,
                recon_weight: 0.3,
                mask_mode: MaskMode::Block,
                ..small_jepa()
            },
        ),
        (
            "jepa/dropout",
            JepaConfig {
                epochs: 2,
                dropout: 0.1,
                error_norm: false,
                ..small_jepa()
            },
        ),
    ] {
        check_rows!(f, name, JepaOd::new(config));
    }
}

#[test]
fn tjepa_detector() {
    let f = Fixture::open("tabular");
    for (name, config) in [
        (
            "tjepa/0",
            TJepaConfig {
                epochs: 0,
                ..small_tjepa()
            },
        ),
        (
            "tjepa/3",
            TJepaConfig {
                dropout: 0.0,
                ..small_tjepa()
            },
        ),
        ("tjepa/dropout", small_tjepa()),
        (
            "tjepa/plain",
            TJepaConfig {
                dropout: 0.0,
                encoder_norm: false,
                n_reg_tokens: 0,
                ..small_tjepa()
            },
        ),
    ] {
        check_rows!(f, name, TJepaOd::new(config));
    }
}

#[test]
fn metrics() {
    let f = Fixture::open("metrics");
    for case in 0..12 {
        let label: Vec<u8> = f
            .values(&format!("{case}/label"))
            .iter()
            .map(|v| *v as u8)
            .collect();
        let score = f.values(&format!("{case}/score"));
        let window = f.values(&format!("{case}/window"))[0] as usize;
        let got = ts_metrics(&label, &score, window).unwrap();
        for (metric, expected) in Metric::ALL.iter().zip(f.values(&format!("{case}/values"))) {
            assert!(
                (got[metric] - expected).abs() < 1e-12,
                "case {case}, {metric}"
            );
        }
    }
    for i in 0..3 {
        let mut x = f.values(&format!("acf/{i}"));
        let expected = x.pop().unwrap() as usize;
        assert_eq!(acf_window(&x), expected);
    }
}
