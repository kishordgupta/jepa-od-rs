//! Stored detectors, whole and damaged.
#![allow(clippy::unwrap_used)]

mod common;

use common::{series, small_jepa, small_tjepa, small_ts, table};
use jepa_od_rs::{
    AnyDetector, Detector, JepaConfig, JepaOd, ModelError, OdError, ParamValue, Score, TJepaConfig,
    TJepaOd, TsJepaConfig, TsJepaOd, Variant,
};

fn ts_bytes(config: TsJepaConfig) -> (TsJepaOd, Vec<u8>) {
    let mut d = TsJepaOd::new(config);
    d.fit(&series(120)).unwrap();
    let bytes = d.to_bytes().unwrap();
    (d, bytes)
}

#[test]
fn every_version_survives_storing() {
    for (name, variant) in Variant::ALL {
        let (mut d, bytes) = ts_bytes(TsJepaConfig {
            variant: *variant,
            epochs: 2,
            score: Score::Multiscale,
            ..small_ts()
        });
        let mut e = TsJepaOd::from_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(e.config(), d.config(), "{name}");
        for (_, s) in Score::ALL {
            d.set_score(s).unwrap();
            e.set_score(s).unwrap();
            assert_eq!(d.threshold(), e.threshold(), "{name}");
            assert_eq!(d.decision_scores(), e.decision_scores(), "{name}");
            assert_eq!(d.labels(), e.labels(), "{name}");
            assert_eq!(
                d.decision_function(&series(60)),
                e.decision_function(&series(60)),
                "{name}"
            );
        }
        assert_eq!(e.to_bytes().unwrap().len(), bytes.len(), "{name}");
    }
}

/// Constants that are names, or that set the size of a part of the network.
#[test]
fn constants_of_a_version_survive_storing() {
    let cases: [(Variant, &str, ParamValue); 8] = [
        (Variant::Intact4Od, "pred_score", "action".into()),
        (Variant::PhaseJepa, "pred_score", "paper".into()),
        (Variant::Intact4Od, "head_width", 24.into()),
        (Variant::DecJepa, "dec_layers", 3.into()),
        (Variant::L2Wm, "rank", 8.into()),
        (Variant::L2Wm, "history", 5.into()),
        (Variant::L2Wm, "n_op_heads", 2.into()),
        (Variant::Ananke, "rollout", 2.into()),
    ];
    for (variant, name, value) in cases {
        let (d, bytes) = ts_bytes(TsJepaConfig {
            variant,
            variant_params: [(name.to_string(), value)].into(),
            epochs: 1,
            ..small_ts()
        });
        let e = TsJepaOd::from_bytes(&bytes).unwrap_or_else(|e| panic!("{variant} {name}: {e}"));
        assert_eq!(e.config(), d.config(), "{variant} {name}");
        assert_eq!(
            d.decision_function(&series(60)),
            e.decision_function(&series(60)),
            "{variant} {name}"
        );
    }
}

/// The check of the sizes must not refuse detectors whose networks are small for
/// their input.
#[test]
fn many_channels_and_long_patches_survive_storing() {
    let x: Vec<Vec<f64>> = (0..260)
        .map(|t| {
            (0..40)
                .map(|c| (0.1 * f64::from(t * (c + 1))).sin())
                .collect()
        })
        .collect();
    for (name, variant) in Variant::ALL {
        let mut d = TsJepaOd::new(TsJepaConfig {
            variant: *variant,
            window_size: 180,
            patch_len: 60,
            d_model: 4,
            n_heads: 1,
            epochs: 0,
            ..TsJepaConfig::default()
        });
        d.fit(&x).unwrap();
        let bytes = d.to_bytes().unwrap();
        let e = TsJepaOd::from_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(d.decision_function(&x), e.decision_function(&x), "{name}");
    }
}

#[test]
fn tabular_detectors_survive_storing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.safetensors");
    let mut d = JepaOd::new(JepaConfig {
        max_tokens: 3,
        ..small_jepa()
    });
    d.fit(&table(80)).unwrap();
    d.save(&path).unwrap();
    let e = JepaOd::load(&path).unwrap();
    assert_eq!(
        d.decision_function(&table(20)),
        e.decision_function(&table(20))
    );

    let mut t = TJepaOd::new(TJepaConfig {
        epochs: 1,
        ..small_tjepa()
    });
    t.fit(&table(80)).unwrap();
    t.save(&path).unwrap(); // replaces the other one
    let any = AnyDetector::load(&path).unwrap();
    assert!(matches!(any, AnyDetector::TJepa(_)));
    assert_eq!(
        t.decision_function(&table(20)),
        any.decision_function(&table(20))
    );
    let wrong = JepaOd::load(&path).unwrap_err();
    assert!(wrong.to_string().contains("TJepa"), "{wrong}");
    // no temporary file is left
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn errors_of_files() {
    assert!(matches!(
        TsJepaOd::default().to_bytes(),
        Err(ModelError::Detector(OdError::NotFitted))
    ));
    assert!(matches!(
        AnyDetector::load("no/such/file"),
        Err(ModelError::Io(_))
    ));
    assert!(matches!(
        AnyDetector::from_bytes(b""),
        Err(ModelError::Format(_))
    ));
    assert!(matches!(
        AnyDetector::from_bytes(&[0xff; 64]),
        Err(ModelError::Format(_))
    ));
}

/// Replace text in the header of a file, keeping the layout valid.
fn edit(bytes: &[u8], from: &str, to: &str) -> Vec<u8> {
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + len]).unwrap();
    assert!(header.contains(from), "{from} is not in the header");
    let mut header = header.replacen(from, to, 1).trim_end().to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&bytes[8 + len..]);
    out
}

/// Options that claim other sizes than the tensors have must be refused before
/// memory is allocated for them.
#[test]
fn lies_about_the_sizes() {
    let (_, bytes) = ts_bytes(TsJepaConfig {
        epochs: 0,
        score: Score::Pred,
        ..small_ts()
    });
    for (from, to) in [
        (r#"\"d_model\":16"#, r#"\"d_model\":1600000"#),
        (r#"\"d_model\":16"#, r#"\"d_model\":18446744073709551614"#),
        (r#"\"n_layers\":2"#, r#"\"n_layers\":900000000"#),
        (r#"\"n_layers\":2"#, r#"\"n_layers\":1"#),
        (r#"\"pred_layers\":1"#, r#"\"pred_layers\":4000000000"#),
        (r#"\"window_size\":40"#, r#"\"window_size\":4000000000"#),
        (r#"\"window_size\":40"#, r#"\"window_size\":45"#),
        (r#"\"patch_len\":5"#, r#"\"patch_len\":0"#),
        (r#"\"patch_len\":5"#, r#"\"patch_len\":8"#),
        (r#"\"n_features\":2"#, r#"\"n_features\":3"#),
        (r#"\"n_features\":2"#, r#"\"n_features\":0"#),
        (
            r#"\"n_mask_samples\":null"#,
            r#"\"n_mask_samples\":99999999999"#,
        ),
        (r#"\"variant\":\"lejepa\""#, r#"\"variant\":\"lewm\""#),
        (r#"\"variant\":\"lejepa\""#, r#"\"variant\":\"other\""#),
        (
            r#"\"variant_params\":{}"#,
            r#"\"variant_params\":{\"a\":1}"#,
        ),
        (r#"\"score\":\"pred\""#, r#"\"score\":\"window\""#),
        (r#"\"format\":1"#, r#"\"format\":2"#),
    ] {
        let damaged = edit(&bytes, from, to);
        assert!(TsJepaOd::from_bytes(&damaged).is_err(), "{to} was accepted");
    }
    assert!(TsJepaOd::from_bytes(&edit(&bytes, r#"\"step\":1"#, r#"\"step\":2"#)).is_ok());

    // a fit with the default score stores a state per score: none may be there twice
    let (_, bytes) = ts_bytes(TsJepaConfig {
        epochs: 0,
        ..small_ts()
    });
    let twice = edit(&bytes, r#"\"score\":\"pred\""#, r#"\"score\":\"embed\""#);
    assert!(TsJepaOd::from_bytes(&twice).is_err());

    // the constants of l2wm that set the sizes of its layers
    let (_, bytes) = ts_bytes(TsJepaConfig {
        epochs: 0,
        variant: Variant::L2Wm,
        variant_params: [
            ("rank".to_string(), 8.into()),
            ("history".to_string(), 2.into()),
        ]
        .into(),
        ..small_ts()
    });
    for (from, to) in [
        (r#"\"rank\":8.0"#, r#"\"rank\":80000.0"#),
        (r#"\"rank\":8.0"#, r#"\"rank\":1e300"#),
        (r#"\"rank\":8.0"#, r#"\"rank\":4.0"#),
        (r#"\"rank\":8.0"#, r#"\"rank\":-8.0"#),
        (r#"\"history\":2.0"#, r#"\"history\":2000000.0"#),
        (r#"\"history\":2.0"#, r#"\"history\":3.0"#),
        (r#"\"history\":2.0"#, r#"\"history\":0.0"#),
    ] {
        let damaged = edit(&bytes, from, to);
        assert!(TsJepaOd::from_bytes(&damaged).is_err(), "{to} was accepted");
    }
}

#[test]
fn damaged_files_do_not_panic() {
    let (_, ts) = ts_bytes(TsJepaConfig {
        epochs: 0,
        d_model: 8,
        score: Score::Window,
        ..small_ts()
    });
    let mut d = JepaOd::new(JepaConfig {
        epochs: 0,
        d_model: 8,
        ..small_jepa()
    });
    d.fit(&table(40)).unwrap();
    for bytes in [ts, d.to_bytes().unwrap()] {
        for len in (0..bytes.len()).step_by(bytes.len() / 60 + 1) {
            assert!(AnyDetector::from_bytes(&bytes[..len]).is_err());
        }
        // one changed byte: an error, or a detector that still works
        let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize + 8;
        for at in (0..header)
            .step_by(13)
            .chain((header..bytes.len()).step_by(997))
        {
            let mut changed = bytes.clone();
            changed[at] ^= 0x15;
            if let Ok(d) = AnyDetector::from_bytes(&changed) {
                let _ = d.decision_function(&series(60));
                let _ = d.decision_function(&table(10));
            }
        }
    }
}
