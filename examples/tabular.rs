//! Find the rows that break the dependencies between their columns, and store the
//! detector.
//!
//! ```bash
//! cargo run --release --example tabular
//! ```

use jepa_od_rs::{Detector, JepaConfig, JepaOd, ProbaMethod};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // the last two columns follow from the first three
    let rows: Vec<Vec<f64>> = (0..1000)
        .map(f64::from)
        .map(|i| ((0.7 * i).sin(), (1.3 * i).cos(), (2.9 * i).sin()))
        .map(|(a, b, c)| vec![a, b, c, a + b, b - 2.0 * c])
        .collect();
    let mut test = rows[500..508].to_vec();
    test[3][4] += 4.0;

    let mut detector = JepaOd::new(JepaConfig {
        contamination: 0.02,
        ..JepaConfig::default()
    });
    detector.fit(&rows[..500])?;

    let path = std::env::temp_dir().join("jepa-od-example.safetensors");
    detector.save(&path)?;
    let detector = JepaOd::load(&path)?;
    std::fs::remove_file(&path)?;

    let scores = detector.decision_function(&test)?;
    let labels = detector.predict(&test)?;
    let proba = detector.predict_proba(&test, ProbaMethod::Linear)?;
    println!("row  score    outlier  probability");
    for (i, ((s, l), p)) in scores.iter().zip(labels).zip(proba).enumerate() {
        println!("{i:<4} {s:>7.3}  {l:<7}  {p:.2}");
    }
    Ok(())
}
