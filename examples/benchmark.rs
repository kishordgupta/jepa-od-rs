//! The Rust half of `scripts/benchmark.py`, which makes the data and runs the
//! Python package on it. Prints one line of JSON per case.

use jepa_od_rs::{Detector, JepaConfig, JepaOd, TJepaConfig, TJepaOd, TsJepaConfig, TsJepaOd};
use serde_json::{json, Value};
use std::error::Error;
use std::path::Path;
use std::time::Instant;

fn read(path: &Path) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let row = |l: &str| l.split(',').map(str::parse).collect();
    Ok(text.lines().map(row).collect::<Result<_, _>>()?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: benchmark DIRECTORY (see scripts/benchmark.py)")?;
    let dir = Path::new(&dir);
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json"))?)?;
    for case in cases {
        let text = |key: &str| case[key].as_str().unwrap_or_default().to_string();
        let options = case["options"].clone();
        let mut detector: Box<dyn Detector> = match text("detector").as_str() {
            "ts" => Box::new(TsJepaOd::new(serde_json::from_value::<TsJepaConfig>(
                options,
            )?)),
            "jepa" => Box::new(JepaOd::new(serde_json::from_value::<JepaConfig>(options)?)),
            _ => Box::new(TJepaOd::new(serde_json::from_value::<TJepaConfig>(
                options,
            )?)),
        };
        let train = read(&dir.join(format!("{}_train.csv", text("data"))))?;
        let test = read(&dir.join(format!("{}_test.csv", text("data"))))?;
        let start = Instant::now();
        detector.fit(&train)?;
        let fit = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let scores = detector.decision_function(&test)?;
        let score = start.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"name": text("name"), "fit": fit, "score": score, "scores": scores})
        );
    }
    Ok(())
}
