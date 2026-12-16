//! Find the anomalies of a series with two channels.
//!
//! ```bash
//! cargo run --release --example time_series
//! ```

use jepa_od_rs::metrics::{acf_window, ts_metrics};
use jepa_od_rs::{Detector, Score, TsJepaConfig, TsJepaOd, Variant};

/// Two sines with a slow drift of the phase; the second half of the data also has
/// a spike and a stretch with the wrong frequency.
fn series(start: usize, n: usize, anomalies: bool) -> (Vec<Vec<f64>>, Vec<u8>) {
    let mut label = vec![0; n];
    let rows = (start..start + n)
        .enumerate()
        .map(|(i, t)| {
            let t = t as f64;
            let mut row = vec![(0.21 * t).sin(), (0.07 * t).cos() + 0.2 * (0.5 * t).sin()];
            if anomalies && i == 400 {
                row[0] += 3.0;
                label[i] = 1;
            }
            if anomalies && (900..960).contains(&i) {
                row[1] = (0.35 * t).cos();
                label[i] = 1;
            }
            row
        })
        .collect();
    (rows, label)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (train, _) = series(0, 2000, false);
    let (test, label) = series(2000, 1500, true);

    let mut detector = TsJepaOd::new(TsJepaConfig {
        variant: Variant::LeJepa,
        // a fit with the multiscale score allows all five scores to be read
        score: Score::Multiscale,
        ..TsJepaConfig::default()
    });
    detector.fit_with_progress(&train, |p| {
        println!("epoch {}/{}: loss {:.4}", p.epoch, p.epochs, p.loss)
    })?;

    let channel: Vec<f64> = test.iter().map(|r| r[0]).collect();
    let window = acf_window(&channel);
    for (name, score) in Score::ALL {
        detector.set_score(score)?;
        let scores = detector.decision_function(&test)?;
        println!("\nscore {name}");
        for (metric, value) in ts_metrics(&label, &scores, window)? {
            println!("  {metric:<15} {value:.3}");
        }
    }
    Ok(())
}
