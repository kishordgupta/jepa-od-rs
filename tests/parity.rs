//! The scores of the Python package, reproduced from the same seed.
//!
//! The references were made by `scripts/make_parity_fixtures.py`, which fits the
//! detectors of jepa-od with the options used here.
#![allow(clippy::unwrap_used)]

mod common;

use common::{deviation, small_jepa, small_tjepa, small_ts, Fixture};
use jepa_od_rs::metrics::{acf_window, ts_metrics, Metric};
use jepa_od_rs::{
    Aggregation, Criterion, Detector, JepaConfig, JepaOd, MaskMode, ParamValue, Score, TJepaConfig,
    TJepaOd, TargetMode, TsJepaConfig, TsJepaOd, Variant,
};

/// Rounding alone, without training.
const UNTRAINED: f64 = 1e-4;
/// Rounding that went through nine training steps.
const TRAINED: f64 = 1e-3;
/// The same for the versions added after jepa-od 0.9.0. They come within 4e-5
/// on the machine that made the references; a term of a loss at half its
/// weight moves the scores by 3e-4 or more.
const LATE: f64 = 2e-4;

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

/// The versions of jepa-od 0.9.0, whose references are in `time_series`; those
/// added up to 0.12.0 are in `late`, those of 0.14.0 in `v014`.
const N_FIRST: usize = 37;
const N_LATE: usize = 47;

/// The file with the references of the version at position `i` of
/// [`Variant::ALL`], and the positions of all versions in that file.
fn part(i: usize) -> (&'static str, std::ops::Range<usize>) {
    match i {
        0..N_FIRST => ("time_series", 0..N_FIRST),
        N_FIRST..N_LATE => ("late", N_FIRST..N_LATE),
        _ => ("v014", N_LATE..Variant::ALL.len()),
    }
}

/// Fit every version whose references are in the file of the version at
/// position `first` and compare all its scores.
fn check_versions(first: usize, epochs: usize, tolerance: impl Fn(Variant) -> f64) {
    let data = Fixture::open("time_series");
    let (train, test) = (data.rows("train"), data.rows("test"));
    let (file, range) = part(first);
    let (f, versions) = (Fixture::open(file), &Variant::ALL[range]);
    let mut wrong = Vec::new();
    for (name, variant) in versions {
        let mut d = TsJepaOd::new(TsJepaConfig {
            variant: *variant,
            epochs,
            score: Score::Multiscale,
            ..small_ts()
        });
        if let Err(e) = d.fit(&train) {
            wrong.push(format!("{name}: {e}"));
            continue;
        }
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
    check_versions(0, 0, |_| UNTRAINED);
}

#[test]
fn trained_versions() {
    check_versions(0, 3, tolerance);
}

#[test]
fn untrained_late_versions() {
    check_versions(N_FIRST, 0, |_| UNTRAINED);
}

#[test]
fn trained_late_versions() {
    check_versions(N_FIRST, 3, |_| LATE);
}

#[test]
fn untrained_versions_of_0_14() {
    check_versions(N_LATE, 0, |_| UNTRAINED);
}

#[test]
fn trained_versions_of_0_14() {
    check_versions(N_LATE, 3, |_| LATE);
}

/// The references of the trained versions are not those of the untrained ones:
/// the test above looks at the effect of training.
#[test]
fn training_changes_the_references() {
    let files = ["time_series", "late", "v014"].map(|name| (name, Fixture::open(name)));
    for (i, (name, _)) in Variant::ALL.iter().enumerate() {
        let (_, f) = files.iter().find(|(file, _)| *file == part(i).0).unwrap();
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

/// Constants of the later versions that change the network, the loss or what
/// a score reads.
#[test]
fn late_version_options() {
    let data = Fixture::open("time_series");
    let (train, test) = (data.rows("train"), data.rows("test"));
    let f = Fixture::open("late");
    let base = |variant: Variant| TsJepaConfig {
        variant,
        epochs: 2,
        score: Score::Multiscale,
        ..small_ts()
    };
    let with = |variant: Variant, params: &[(&str, ParamValue)]| TsJepaConfig {
        variant_params: params
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
        ..base(variant)
    };
    let cases = [
        (
            "intact-action",
            with(Variant::Intact4Od, &[("pred_score", "action".into())]),
        ),
        (
            "phase-paper",
            with(Variant::PhaseJepa, &[("pred_score", "paper".into())]),
        ),
        (
            "ada-two-steps",
            TsJepaConfig {
                step: 3,
                ..with(
                    Variant::AdaJepa,
                    &[("adapt_steps", 2.into()), ("buffer", 3.into())],
                )
            },
        ),
        (
            "migreg-subspaces",
            with(
                Variant::MigReg,
                &[("subspace_dim", 4.into()), ("n_bases", 2.into())],
            ),
        ),
        (
            "tdcare-gap",
            with(
                Variant::TdCare,
                &[("gap", 3.into()), ("hard_share", 0.5.into())],
            ),
        ),
        (
            "decjepa-always",
            with(
                Variant::DecJepa,
                &[("p_corrupt", 1.0.into()), ("dec_layers", 1.into())],
            ),
        ),
        (
            "apjepa-pair",
            with(
                Variant::ApJepa,
                &[("reg_weight", 1.0.into()), ("pair_weight", 100.0.into())],
            ),
        ),
        (
            "glimpse-norm",
            TsJepaConfig {
                patch_len: 4,
                encoder_norm: Some(true),
                pred_layers: 2,
                ..base(Variant::Glimpse)
            },
        ),
    ];
    let mut wrong = Vec::new();
    for (name, config) in cases {
        let mut d = TsJepaOd::new(config);
        d.fit(&train).unwrap();
        for (s, score) in Score::ALL {
            d.set_score(score).unwrap();
            let got = d.decision_function(&test).unwrap();
            let off = deviation(&got, &f.values(&format!("option/{name}/{s}")));
            if off > LATE {
                wrong.push(format!("{name}, score {s}: off by {off:.1e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Constants of the versions of jepa-od 0.14.0 that change the loss, the
/// network or the rollouts.
#[test]
fn options_of_the_versions_of_0_14() {
    let data = Fixture::open("time_series");
    let (train, test) = (data.rows("train"), data.rows("test"));
    let f = Fixture::open("v014");
    let with = |variant: Variant, params: &[(&str, ParamValue)]| TsJepaConfig {
        variant,
        epochs: 2,
        score: Score::Multiscale,
        variant_params: params
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
        ..small_ts()
    };
    let cases = [
        (
            "pireg-weights",
            TsJepaConfig {
                sigreg_slices: 5,
                ..with(
                    Variant::PiReg,
                    &[("reg_weight", 8.0.into()), ("cov_weight", 0.25.into())],
                )
            },
        ),
        (
            "atlas-plain",
            with(Variant::Atlas, &[("relational_weight", 0.0.into())]),
        ),
        (
            "atlas-relational",
            with(
                Variant::Atlas,
                &[
                    ("reg_weight", 0.5.into()),
                    ("relational_weight", 2.0.into()),
                ],
            ),
        ),
        (
            "l2wm-operator",
            TsJepaConfig {
                d_model: 18,
                ..with(
                    Variant::L2Wm,
                    &[
                        ("rank", 6.into()),
                        ("n_op_heads", 4.into()),
                        ("history", 2.into()),
                        ("rollout", 3.into()),
                    ],
                )
            },
        ),
        (
            "l2wm-long",
            TsJepaConfig {
                lr: 5e-3,
                ..with(
                    Variant::L2Wm,
                    &[("history", 1.into()), ("rollout", 20.into())],
                )
            },
        ),
        (
            "ananke-rollout",
            with(
                Variant::Ananke,
                &[
                    ("rollout", 2.into()),
                    ("radial_weight", 1.0.into()),
                    ("ref_batch", 32.into()),
                ],
            ),
        ),
        (
            "ananke-long",
            TsJepaConfig {
                encoder_norm: Some(true),
                lr: 5e-3,
                ..with(Variant::Ananke, &[("rollout", 30.into())])
            },
        ),
        (
            "ananke-rates",
            TsJepaConfig {
                lr: 2e-2,
                epochs: 8,
                ..with(Variant::Ananke, &[("radial_weight", 4.0.into())])
            },
        ),
    ];
    let mut wrong = Vec::new();
    for (name, config) in cases {
        let mut d = TsJepaOd::new(config);
        if let Err(e) = d.fit(&train) {
            wrong.push(format!("{name}: {e}"));
            continue;
        }
        for (s, score) in Score::ALL {
            d.set_score(score).unwrap();
            let got = d.decision_function(&test).unwrap();
            let off = deviation(&got, &f.values(&format!("option/{name}/{s}")));
            if off > LATE {
                wrong.push(format!("{name}, score {s}: off by {off:.1e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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
