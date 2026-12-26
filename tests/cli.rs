//! The command-line program from end to end.
#![cfg(feature = "cli")]
#![allow(clippy::unwrap_used)]

mod common;

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jepa-od"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn ok(dir: &Path, args: &[&str]) -> String {
    let out = run(dir, args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn fails(dir: &Path, args: &[&str]) -> String {
    let out = run(dir, args);
    assert!(!out.status.success(), "{args:?} should fail");
    String::from_utf8(out.stderr).unwrap()
}

/// A labelled series with a timestamp column.
fn write_series(dir: &Path) {
    let mut f = std::fs::File::create(dir.join("train.csv")).unwrap();
    let mut g = std::fs::File::create(dir.join("test.csv")).unwrap();
    writeln!(f, "time,a,b,label").unwrap();
    writeln!(g, "time,a,b,label").unwrap();
    for (t, row) in common::series(300).into_iter().enumerate() {
        let (a, b) = (row[0], row[1]);
        writeln!(f, "{t},{a},{b},0").unwrap();
        let odd = (150..160).contains(&t);
        writeln!(g, "{t},{},{b},{}", if odd { 4.0 } else { a }, u8::from(odd)).unwrap();
    }
}

const SMALL: [&str; 12] = [
    "--set",
    "window_size=40",
    "--set",
    "patch_len=5",
    "--set",
    "d_model=16",
    "--set",
    "n_heads=2",
    "--set",
    "epochs=2",
    "--drop",
    "time,label",
];

#[test]
fn fit_score_evaluate() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_series(dir);
    let fit = [
        &[
            "fit",
            "train.csv",
            "--model",
            "m.safetensors",
            "--set",
            "score=multiscale",
        ],
        &SMALL[..],
    ]
    .concat();
    ok(dir, &fit);
    let scores = ok(
        dir,
        &[
            "score",
            "test.csv",
            "--model",
            "m.safetensors",
            "--columns",
            "a,b",
        ],
    );
    let lines: Vec<&str> = scores.lines().collect();
    assert_eq!((lines.len(), lines[0]), (301, "row,score,outlier"));
    assert!(lines[156].ends_with(",1"), "{}", lines[156]);

    // scores and labels side by side
    let mut joined = String::from("label,score,a\n");
    let test = std::fs::read_to_string(dir.join("test.csv")).unwrap();
    for (s, t) in lines.iter().zip(test.lines()).skip(1) {
        let (s, t): (Vec<&str>, Vec<&str>) = (s.split(',').collect(), t.split(',').collect());
        joined += &format!("{},{},{}\n", t[3], s[1], t[1]);
    }
    std::fs::write(dir.join("joined.csv"), joined).unwrap();
    let table = ok(dir, &["evaluate", "joined.csv", "--series", "a"]);
    let auc = table
        .lines()
        .find_map(|l| l.strip_prefix("AUC-ROC,"))
        .unwrap();
    assert!(auc.parse::<f64>().unwrap() > 0.9, "{table}");
    assert_eq!(table.lines().count(), 10);

    // another score of the same detector, from the standard input to a file
    let mut child = Command::new(env!("CARGO_BIN_EXE_jepa-od"))
        .current_dir(dir)
        .args([
            "score",
            "-",
            "-m",
            "m.safetensors",
            "--drop",
            "0,3",
            "--score",
            "embed",
            "-o",
            "out.csv",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(test.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
    assert_ne!(
        std::fs::read_to_string(dir.join("out.csv")).unwrap(),
        scores
    );
}

#[test]
fn options_come_from_a_file_and_the_command_line() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_series(dir);
    let json = ok(dir, &["defaults", "jepa"]);
    std::fs::write(
        dir.join("c.json"),
        json.replace("\"epochs\": 30", "\"epochs\": 1"),
    )
    .unwrap();
    let base = [
        "fit",
        "train.csv",
        "-m",
        "m",
        "-d",
        "jepa",
        "-c",
        "c.json",
        "--drop",
        "label",
    ];
    let out = run(dir, &base);
    let log = String::from_utf8(out.stderr).unwrap();
    assert!(log.contains("epoch 1/1"), "{log}");
    let out = run(
        dir,
        &[
            &base[..],
            &["--set", "epochs=2", "--set", "mask_mode=block"],
        ]
        .concat(),
    );
    let log = String::from_utf8(out.stderr).unwrap();
    assert!(log.contains("epoch 2/2"), "{log}");
    let out = run(dir, &[&base[..], &["--quiet"]].concat());
    assert!(out.status.success() && out.stderr.is_empty());
}

#[test]
fn mistakes_are_explained() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_series(dir);
    let fit = |more: &[&str]| {
        fails(
            dir,
            &[&["fit", "train.csv", "-m", "m"], &SMALL[..], more].concat(),
        )
    };
    assert!(fit(&["--set", "windowsize=3"]).contains("windowsize"));
    assert!(fit(&["--set", "variant=jepa"]).contains("unknown variant"));
    assert!(fit(&["--set", "epochs"]).contains("NAME=VALUE"));
    assert!(fit(&["--set", "window_size=41"]).contains("multiple of patch_len"));
    assert!(fit(&["--columns", "c"]).contains("the columns are time, a, b, label"));
    assert!(fit(&["--config", "none.json"]).contains("none.json"));
    assert!(fails(dir, &["score", "train.csv", "-m", "train.csv"])
        .contains("not a valid detector file"));
    std::fs::write(dir.join("text.csv"), "a,b\n1,2\n3,x\n").unwrap();
    let message = fails(dir, &["fit", "text.csv", "-m", "m"]);
    assert!(
        message.contains("data row 2, column \"b\": \"x\" is not a number"),
        "{message}"
    );
    assert!(!dir.join("m").exists());
}

/// A constant of a version that is a name, and one that the version chooses.
#[test]
fn constants_that_are_words() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_series(dir);
    let fit = |sets: &[&'static str]| -> Vec<&'static str> {
        let start = ["fit", "train.csv", "--model", "m.safetensors", "--quiet"];
        let sets = sets.iter().flat_map(|s| ["--set", *s]);
        start.into_iter().chain(SMALL).chain(sets).collect()
    };
    let args = fit(&[
        "variant=intact-4od-jepa",
        "score=pred",
        "variant_params.pred_score=action",
        "variant_params.head_width=auto",
    ]);
    ok(dir, &args);
    let score = ["score", "test.csv", "--model", "m.safetensors"];
    let scores = ok(dir, &[&score[..], &["--drop", "time,label"]].concat());
    assert_eq!(scores.lines().count(), 301);
    let args = fit(&["variant=phasejepa", "variant_params.pred_score=action"]);
    let message = fails(dir, &args);
    assert!(
        message.contains("must be one of [\"error\", \"paper\"]"),
        "{message}"
    );
}

#[test]
fn lists_the_versions() {
    let out = ok(Path::new("."), &["variants"]);
    assert_eq!(out.lines().count(), 47);
    assert_eq!(out.lines().filter(|l| l.contains(" stable ")).count(), 16);
    assert!(out.contains("cov_weight=80"));
}
