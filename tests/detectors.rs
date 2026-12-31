//! Behaviour that does not depend on the Python package.
#![allow(clippy::unwrap_used)]

mod common;

use common::{series, small_jepa, small_tjepa, small_ts, table};
use jepa_od_rs::metrics::auc_roc;
use jepa_od_rs::{
    Detector, JepaConfig, JepaOd, MaskMode, OdError, ParamValue, ProbaMethod, Score, TJepaConfig,
    TJepaOd, TsJepaConfig, TsJepaOd, Variant,
};

fn fitted(config: TsJepaConfig) -> TsJepaOd {
    let mut d = TsJepaOd::new(config);
    d.fit(&series(250)).unwrap();
    d
}

fn message(e: OdError) -> String {
    e.to_string()
}

#[test]
fn finds_a_break_in_a_series() {
    let mut test = series(300);
    let mut label = vec![0u8; 300];
    for t in 140..155 {
        test[t][0] = 2.5 - test[t][0];
        label[t] = 1;
    }
    for score in [
        Score::Pred,
        Score::Embed,
        Score::Combined,
        Score::Window,
        Score::Multiscale,
    ] {
        let d = fitted(TsJepaConfig {
            epochs: 5,
            score,
            ..small_ts()
        });
        let auc = auc_roc(&label, &d.decision_function(&test).unwrap()).unwrap();
        assert!(auc > 0.9, "{score:?}: {auc}");
    }
}

/// A series detector made without a score has the multiscale one, which
/// keeps all five.
#[test]
fn the_default_score_of_a_series() {
    assert_eq!(TsJepaConfig::default().score, Score::Multiscale);
    // options without a score, as a file for `fit --config` may be
    let read: TsJepaConfig = serde_json::from_str("{\"epochs\": 1}").unwrap();
    assert_eq!(read.score, Score::Multiscale);

    let config = TsJepaConfig {
        epochs: 1,
        ..small_ts()
    };
    let mut d = fitted(config.clone());
    let named = fitted(TsJepaConfig {
        score: Score::Multiscale,
        ..config.clone()
    });
    assert_eq!(
        d.decision_scores().unwrap(),
        named.decision_scores().unwrap()
    );
    let pred = fitted(TsJepaConfig {
        score: Score::Pred,
        ..config
    });
    assert_ne!(
        d.decision_scores().unwrap(),
        pred.decision_scores().unwrap()
    );
    for (name, score) in Score::ALL {
        d.set_score(score).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    d.set_score(Score::Pred).unwrap();
    assert_eq!(
        d.decision_scores().unwrap(),
        pred.decision_scores().unwrap()
    );
}

#[test]
fn finds_rows_that_break_a_dependency() {
    let train = table(400);
    let mut test = table(500).split_off(400);
    let mut label = vec![0u8; 100];
    for i in (0..100).step_by(10) {
        // no longer the sum of the first two
        test[i][3] -= 4.0 * test[i][3].signum();
        label[i] = 1;
    }
    let mut a = JepaOd::new(JepaConfig {
        epochs: 15,
        ..small_jepa()
    });
    let mut b = TJepaOd::new(TJepaConfig {
        epochs: 15,
        ..small_tjepa()
    });
    for d in [&mut a as &mut dyn Detector, &mut b] {
        d.fit(&train).unwrap();
        let auc = auc_roc(&label, &d.decision_function(&test).unwrap()).unwrap();
        assert!(auc > 0.9, "{auc}");
    }
}

#[test]
fn fitted_attributes_fit_together() {
    let d = fitted(TsJepaConfig {
        epochs: 1,
        contamination: 0.05,
        ..small_ts()
    });
    let (scores, labels) = (d.decision_scores().unwrap(), d.labels().unwrap());
    assert_eq!((scores.len(), labels.len()), (250, 250));
    let flagged = labels.iter().filter(|l| **l == 1).count();
    assert!((10..=13).contains(&flagged), "{flagged}");
    let t = d.threshold().unwrap();
    assert!(scores
        .iter()
        .zip(labels)
        .all(|(s, l)| (*s > t) == (*l == 1)));
    // the training series scored again
    let again = d.decision_function(&series(250)).unwrap();
    assert!(again.iter().zip(scores).all(|(a, b)| (a - b).abs() < 1e-9));
    for method in [ProbaMethod::Linear, ProbaMethod::Unify] {
        let p = d.predict_proba(&series(100), method).unwrap();
        assert!(p.iter().all(|p| (0.0..=1.0).contains(p)));
    }
}

#[test]
fn the_seed_decides_the_scores() {
    let run = |random_state| {
        fitted(TsJepaConfig {
            epochs: 1,
            random_state,
            ..small_ts()
        })
        .decision_scores()
        .unwrap()
        .to_vec()
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

#[test]
fn the_number_of_threads_does_not_matter() {
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let ts = fitted(TsJepaConfig {
                epochs: 2,
                score: Score::Multiscale,
                ..small_ts()
            });
            let mut rows = JepaOd::new(small_jepa());
            rows.fit(&table(150)).unwrap();
            [
                ts.decision_scores().unwrap().to_vec(),
                rows.decision_scores().unwrap().to_vec(),
            ]
        })
    };
    let one = run(1);
    assert_eq!(one, run(3));
    assert_eq!(one, run(8));
}

#[test]
fn detectors_can_be_shared_between_threads() {
    fn check<T: Send + Sync + Clone + std::fmt::Debug>() {}
    check::<TsJepaOd>();
    check::<JepaOd>();
    check::<TJepaOd>();
    let d = fitted(TsJepaConfig {
        epochs: 1,
        ..small_ts()
    });
    let expected = d.decision_function(&series(80)).unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(d.decision_function(&series(80)).unwrap(), expected));
        }
    });
}

#[test]
fn scores_can_be_switched_after_a_window_fit() {
    let mut d = fitted(TsJepaConfig {
        epochs: 1,
        score: Score::Window,
        ..small_ts()
    });
    for (_, s) in Score::ALL {
        d.set_score(s).unwrap();
        let t = d.threshold().unwrap();
        let flagged = d
            .decision_scores()
            .unwrap()
            .iter()
            .filter(|v| **v > t)
            .count();
        assert!((10..=40).contains(&flagged), "{s:?}: {flagged}");
    }
    // without the Gaussian of the windows only the token scores are there
    let mut d = fitted(TsJepaConfig {
        epochs: 1,
        score: Score::Pred,
        ..small_ts()
    });
    d.set_score(Score::Combined).unwrap();
    assert!(d.set_score(Score::Window).is_err());
    assert_eq!(d.config().score, Score::Combined);
}

#[test]
fn progress_is_reported() {
    let mut seen = Vec::new();
    let mut d = TsJepaOd::new(TsJepaConfig {
        epochs: 10,
        variant: Variant::MadJepa,
        ..small_ts()
    });
    d.fit_with_progress(&series(250), |p| {
        seen.push((p.stage, p.epoch, p.epochs, p.loss.is_finite()))
    })
    .unwrap();
    assert_eq!(seen.len(), 10);
    assert_eq!(seen[3], ("train", 4, 4, true));
    assert_eq!(seen[8], ("distillation", 5, 5, true));
    assert_eq!(seen[9], ("classifier", 1, 1, true));
}

#[test]
fn embeddings_have_one_vector_per_token() {
    let mut d = JepaOd::new(JepaConfig {
        epochs: 1,
        ..small_jepa()
    });
    d.fit(&table(60)).unwrap();
    let e = d.token_embeddings(&table(7)).unwrap();
    assert_eq!(e.shape, [7, 5, 16]);
    assert_eq!(e.token(6, 4), &e.values[7 * 5 * 16 - 16..]);
    assert!(d.n_parameters().unwrap() > 1000);
}

#[test]
fn small_inputs() {
    // fewer rows than a batch, constant columns, one channel, the shortest series
    let mut d = JepaOd::new(small_jepa());
    let rows: Vec<Vec<f64>> = (0..9)
        .map(|i| vec![f64::from(i), 3.0, f64::from(i * i)])
        .collect();
    d.fit(&rows).unwrap();
    assert!(d.decision_scores().unwrap().iter().all(|s| s.is_finite()));

    for (name, v) in Variant::ALL {
        let mut d = TsJepaOd::new(TsJepaConfig {
            variant: *v,
            window_size: 15,
            patch_len: 5,
            epochs: 2,
            d_model: 8,
            n_heads: 2,
            ..TsJepaConfig::default()
        });
        let x: Vec<Vec<f64>> = (0..20).map(|t| vec![(0.9 * f64::from(t)).sin()]).collect();
        d.fit(&x).unwrap_or_else(|e| panic!("{name}: {e}"));
        let s = d.decision_function(&x[..15]).unwrap();
        assert!(s.len() == 15 && s.iter().all(|v| v.is_finite()), "{name}");
    }
}

#[test]
fn constant_series() {
    let x = vec![vec![4.0, -1.0]; 120];
    let mut d = TsJepaOd::new(TsJepaConfig {
        epochs: 1,
        ..small_ts()
    });
    d.fit(&x).unwrap();
    assert!(d.decision_scores().unwrap().iter().all(|s| s.is_finite()));
}

#[test]
fn wrong_input_is_an_error() {
    let mut d = TsJepaOd::new(TsJepaConfig {
        epochs: 0,
        ..small_ts()
    });
    assert_eq!(d.decision_function(&series(50)), Err(OdError::NotFitted));
    assert_eq!(d.threshold(), Err(OdError::NotFitted));
    assert_eq!(d.fit(&[]), Err(OdError::EmptyInput));
    assert_eq!(d.fit(&[vec![1.0], vec![]]), Err(OdError::RaggedInput));
    assert!(message(d.fit(&series(44)).unwrap_err()).contains("44 timestamps"));
    let mut bad = series(100);
    bad[17][1] = f64::NAN;
    assert!(message(d.fit(&bad).unwrap_err()).contains("row 17, column 1"));

    d.fit(&series(100)).unwrap();
    assert!(d.decision_function(&series(39)).is_err());
    let one_channel = vec![vec![0.0]; 100];
    let mismatch = OdError::DimensionMismatch {
        expected: 2,
        got: 1,
    };
    assert_eq!(d.decision_function(&one_channel), Err(mismatch));

    let mut d = JepaOd::new(small_jepa());
    assert!(message(d.fit(&one_channel).unwrap_err()).contains("at least 2 features"));
    assert!(d.set_score(Score::Window).is_err());
}

/// A failed fit leaves the detector as it was.
#[test]
fn a_failed_fit_keeps_the_old_state() {
    let mut d = fitted(TsJepaConfig {
        epochs: 0,
        ..small_ts()
    });
    let before = d.decision_scores().unwrap().to_vec();
    assert!(d.fit(&series(10)).is_err());
    assert_eq!(d.decision_scores().unwrap(), before);
}

#[test]
fn diverging_training_is_an_error() {
    let mut d = TsJepaOd::new(TsJepaConfig {
        lr: 1e30,
        epochs: 3,
        grad_clip: None,
        ..small_ts()
    });
    assert!(message(d.fit(&series(250)).unwrap_err()).contains("diverged"));
}

#[test]
fn wrong_options_are_errors() {
    let set = |f: &dyn Fn(&mut TsJepaConfig)| {
        let mut c = small_ts();
        f(&mut c);
        message(TsJepaOd::new(c).fit(&series(250)).unwrap_err())
    };
    assert!(set(&|c| c.window_size = 42).contains("multiple of patch_len"));
    assert!(set(&|c| c.window_size = 5).contains("at least 2 patches"));
    assert!(set(&|c| c.patch_len = 0).contains("patch_len"));
    assert!(set(&|c| c.step = 0).contains("step"));
    assert!(set(&|c| c.batch_size = 0).contains("batch_size"));
    assert!(set(&|c| c.n_heads = 3).contains("multiple of n_heads"));
    assert!(set(&|c| c.mask_ratio = 1.0).contains("mask_ratio"));
    assert!(set(&|c| c.contamination = 0.7).contains("contamination"));
    assert!(set(&|c| c.lr = f64::NAN).contains("lr"));
    assert!(set(&|c| c.dropout = 1.0).contains("dropout"));
    assert!(set(&|c| c.ema_momentum = Some(2.0)).contains("ema_momentum"));
    let recon = set(&|c| {
        c.recon_weight = 1.0;
        c.variant = Variant::LeWm;
    });
    assert!(recon.contains("recon_weight"));

    let param = |variant, name: &str, value: ParamValue| {
        set(&|c| {
            c.variant = variant;
            c.variant_params = [(name.to_string(), value.clone())].into();
        })
    };
    assert!(param(Variant::LeJepa, "x", 1.into()).contains("known: none"));
    assert!(param(Variant::VicReg, "cov", 1.into()).contains("cov_weight"));
    assert!(param(Variant::VicReg, "cov_weight", true.into()).contains("no value"));
    assert!(param(Variant::LpJepa, "p", 3.into()).contains("must be 1 or 2"));
    assert!(param(Variant::CfJepa, "crop_ratio", [0.9, 0.1].into()).contains("crop_ratio"));
    assert!(param(Variant::MadJepa, "shift", [0.9, 0.1, 3.0].into()).contains("no value"));
    // the constants of the versions added after jepa-od 0.9.0
    let intact = Variant::Intact4Od;
    assert!(param(intact, "pred_score", "other".into()).contains("must be one of"));
    assert!(param(intact, "pred_score", 1.into()).contains("no value"));
    assert!(param(intact, "head_width", "wide".into()).contains("no value"));
    assert!(param(intact, "head_width", 0.into()).contains("at least 1"));
    assert!(param(Variant::PhaseJepa, "pred_score", "action".into()).contains("must be one of"));
    assert!(param(Variant::PhaseJepa, "freq_min", 0.into()).contains("freq_min <= freq_max"));
    assert!(param(Variant::PhaseJepa, "n_pairs", 0.into()).contains("at least 1"));
    assert!(param(Variant::MigReg, "subspace_dim", 5.into()).contains("must divide d_model"));
    assert!(param(Variant::MigReg, "n_bases", 0.into()).contains("at least 1"));
    assert!(param(Variant::AdaJepa, "adapt_lr", (-1.0).into()).contains("must not be negative"));
    assert!(param(Variant::AdaJepa, "buffer", 0.into()).contains("at least 1"));
    assert!(param(Variant::TdCare, "hard_share", 2.into()).contains("between 0 and 1"));
    assert!(param(Variant::DecJepa, "dec_layers", 0.into()).contains("at least 1"));
    assert!(param(Variant::DecJepa, "cutoff", [0.1].into()).contains("no value"));
    // the constants of the versions of jepa-od 0.14.0
    assert!(param(Variant::L2Wm, "rank", 6.into()).contains("multiple of the 4 heads"));
    assert!(param(Variant::L2Wm, "rank", 2.into()).contains("multiple of the 4 heads"));
    assert!(param(Variant::L2Wm, "rank", (-4).into()).contains("whole number"));
    assert!(param(Variant::L2Wm, "rank", "wide".into()).contains("no value"));
    assert!(param(Variant::L2Wm, "history", 0.into()).contains("at least 1"));
    assert!(param(Variant::L2Wm, "n_op_heads", 0.into()).contains("at least 1"));
    assert!(param(Variant::L2Wm, "rollout", 0.into()).contains("at least 1"));
    assert!(param(Variant::Ananke, "rollout", 0.into()).contains("at least 1"));
    assert!(param(Variant::Atlas, "sigreg_weight", 1.into()).contains("relational_weight"));
    let blocks = set(&|c| {
        c.variant = Variant::Ananke;
        (c.d_model, c.n_heads) = (18, 2);
    });
    assert!(blocks.contains("multiple of 4"), "{blocks}");

    let mut c = small_tjepa();
    c.ctx_share = (0.5, 0.2);
    assert!(message(TJepaOd::new(c).fit(&table(50)).unwrap_err()).contains("ctx_share"));
}

/// Every mask mode and an even and an odd number of patches.
#[test]
fn mask_modes() {
    for (name, mask_mode) in MaskMode::ALL {
        for window_size in [35, 40] {
            let d = fitted(TsJepaConfig {
                mask_mode,
                window_size,
                epochs: 1,
                ..small_ts()
            });
            assert!(
                d.decision_scores().unwrap().iter().all(|s| s.is_finite()),
                "{name}"
            );
        }
    }
}
