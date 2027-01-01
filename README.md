# jepa-od-rs

[![CI](https://github.com/kishordgupta/jepa-od-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kishordgupta/jepa-od-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/jepa-od-rs.svg)](https://crates.io/crates/jepa-od-rs)
[![docs.rs](https://img.shields.io/docsrs/jepa-od-rs?label=docs.rs)](https://docs.rs/jepa-od-rs)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](Cargo.toml)
[![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-blue.svg)](LICENSE)

Outlier detection with Joint-Embedding Predictive Architectures (JEPA) in Rust, for time series and
tabular data. It is a port of the Python package [jepa-od](https://github.com/kishordgupta/jepa-od) and
**returns the same scores for the same options and seed**, without Python or PyTorch.

A JEPA learns by predicting the representation of a hidden part of an input from the visible part. The
detectors score a sample by how badly that prediction fails (`pred`) and by how far its embeddings lie
from those of the training data (`embed`).

| detector | data |
|---|---|
| `TsJepaOd` | univariate and multivariate time series: one score per timestamp, 51 selectable JEPA versions |
| `JepaOd` | rows of features: a small token Transformer trained with SIGReg (LeJEPA) or an EMA target |
| `TJepaOd` | rows of features, trained with the recipe of T-JEPA |

All three implement the `Detector` trait of [pyod-rs](https://crates.io/crates/pyod-rs). The module
`metrics` computes the nine evaluation measures of the TSB-AD benchmark.

**Try it in the browser:** the [demo page](https://kishordgupta.github.io/jepa-od-js/) finds anomalies in a CSV file of yours, or in a
sample series, without an installation. It runs
[jepa-od-js](https://github.com/kishordgupta/jepa-od-js), the JavaScript port of the time-series detector with
the 16 stable JEPA versions. Everything happens in the page: the file is not sent anywhere.

## Install

As a library:

```toml
[dependencies]
jepa-od-rs = "0.4"
```

As a command-line program:

```bash
cargo install jepa-od-rs --features cli
```

It needs Rust 1.95 or later and nothing else.

## Library

```rust,no_run
use jepa_od_rs::{Detector, Score, TsJepaConfig, TsJepaOd, Variant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // one row per timestamp, one column per channel
    let train: Vec<Vec<f64>> = (0..600).map(|t| vec![(0.2 * t as f64).sin()]).collect();

    let mut detector = TsJepaOd::new(TsJepaConfig {
        variant: Variant::LeWm,
        score: Score::Combined,
        ..TsJepaConfig::default()
    });
    detector.fit(&train)?;

    let scores = detector.decision_function(&train)?; // higher = more abnormal
    let labels = detector.predict(&train)?;           // 1 above the fitted threshold
    assert_eq!(scores.len(), labels.len());

    detector.save("detector.safetensors")?;
    let same = TsJepaOd::load("detector.safetensors")?;
    assert_eq!(same.decision_function(&train)?, scores);
    Ok(())
}
```

`JepaOd` and `TJepaOd` work the same way on rows of features. [examples/](examples) has a program for
each kind of data.

## Command line

```bash
jepa-od fit train.csv --model m.safetensors --drop time --set variant=lewm --set epochs=5
jepa-od score test.csv --model m.safetensors --drop time > scores.csv
jepa-od evaluate labelled.csv --label label --score score
```

`jepa-od defaults` prints all options as JSON, which `fit --config` reads; `--detector jepa` and
`--detector tjepa` are for rows of features; `jepa-od variants` lists the JEPA versions.

## Scores

| score | what it measures | unit |
|---|---|---|
| `pred` | distance between the predicted and the actual embedding of a hidden token | one token |
| `embed` | Mahalanobis distance of a token embedding to the Gaussian of the training embeddings | one token |
| `combined` | mean of `pred` and `embed` after standardising each | one token |
| `window` | Mahalanobis distance of the embeddings of a whole window | one window (`TsJepaOd` only) |
| `multiscale` | mean of `embed` and `window` after standardising each | both (`TsJepaOd` only) |

A token is a feature of a row or a patch of `patch_len` timestamps. `window` suits anomalies that last
longer than a patch and is blunt on single points; the others are the opposite. A fit with `window` or
`multiscale` allows all five scores to be read with `set_score`, each with a threshold of its own.

The default is `combined` for `JepaOd` and `TJepaOd` and `multiscale` for `TsJepaOd`, as in jepa-od 0.12;
up to version 0.2 of this crate it was `pred` for `TsJepaOd`. Two constants of `variant_params` act on
`pred` and `combined` only and have no effect with the default: `pred_score` of `intact-4od-jepa` and
`phasejepa`, and `score_levels` of `scorejepa`.

## JEPA versions

`variant` selects the recipe that trains the network of `TsJepaOd`. Sixteen versions are stable:
`lejepa` (the default), `ijepa`, `tsjepa`, `tjepa`, `vjepa`, `vjepa21`, `cjepa`, `sjepa`, `salt`, `vicreg`,
`kerjepa`, `lpjepa`, `lambdajepa`, `lenepa`, `lewm` and `cfjepa`. Thirty-five more are experimental and can
change in a minor release. The documentation of `Variant` names the paper of each, and
`variant_params` overrides their constants.

The Python package wrote every version from its paper, not from the authors' code, and this crate follows
the Python package, not the papers. Several versions leave out or change a part of their paper, and with
two exceptions the papers define no anomaly score: the scores are the detector's. The page
[`docs/variants.md`](https://github.com/kishordgupta/jepa-od/blob/main/docs/variants.md) of the Python
package says where each version departs from its paper.

Three of the versions added with jepa-od 0.10 to 0.12 behave unlike the others:

- **`intact-4od-jepa`** is not its paper's model. INTACT is trained on recorded actions, which a series
  does not have; the change of the series from one patch to the next stands in for them.
- **`adajepa`** keeps learning from the series it scores: after every new patch, one step of Adam on the
  newest window. Every call of `decision_function` starts from the fitted weights and gives the same
  scores, but scoring reads the windows one after the other and takes much longer than for the other
  versions. `variant_params` with `adapt_steps = 0` turns the updates off.
- **`phasejepa`** has embeddings of `d_model / 2` values, one per mode, and ignores `n_heads`, `n_layers`
  and `dropout`; so does `apjepa`, whose network is a per-patch encoder alone.

The four versions of jepa-od 0.14 are `pireg`, `atlas`, `l2wm` and `ananke`. Two of them have needs of
their own:

- **`l2wm`** has no Transformer: the next embedding is the present one plus an update of low rank. It
  ignores `n_heads`, `n_layers`, `pred_layers`, `dropout` and `encoder_norm`. Its predictor learns slowly;
  the Python package found its `pred` score no better than chance after the default 10 epochs. The
  scores that read the embeddings do not depend on the predictor.
- **`ananke`** needs a `d_model` that is a multiple of 4: an embedding is a set of points on
  hyperboloids, four numbers each.

## The same scores as the Python package

Initial weights, batch order, masks, projections and dropout come from PyTorch's and NumPy's random
number generators, which this crate reproduces. The tests compare it with scores stored from the Python
package and PyTorch 2.15: all 51 versions, untrained and trained, with all five scores, both tabular
detectors, and the metrics. The references of the first 37 versions were made with jepa-od 0.9.0, those
of the next ten with jepa-od 0.12.0 and those of the last four with jepa-od 0.14.0.

| | largest difference, in standard deviations of the score |
|---|---|
| untrained networks, all versions | 2e-5 |
| trained, 47 of 51 versions and both tabular detectors | 4e-5 |
| trained `lenepa`, `sadl`, `cfjepa` | 4e-3 to 7e-2 |
| trained `gmmjepa` | 5e-1 |
| metrics | 1e-12 |

What to expect beyond the tests:

- **Long training is chaotic.** Rounding differences grow exponentially with the number of training
  steps. For `JepaOd` on 5,000 rows they were 1e-4 standard deviations after 1,100 steps, 5e-3 after 1,700
  and about 1 after 2,300. The Python package drifts from itself along the same curve when only the order
  of its additions changes. These are different results of the same method, not worse ones: in the last
  row of the table below the scores differ by 0.2 and the ROC AUC by 0.001.
- **`lenepa`, `sadl` and `cfjepa`** have biases in front of a batch normalisation. Their true gradient
  is zero, and Adam turns the rounding error that is left into full steps. With these biases frozen,
  `sadl` and `cfjepa` agree to 4e-6.
- **`gmmjepa`** starts its Gaussian mixture from another k-means than scikit-learn's.
- **`migreg`** builds its frames with a port of PyTorch's L-BFGS. For subspaces of up to 8 dimensions
  with 2 and 4 bases they agree with PyTorch's to 3e-8; larger ones are not compared.
- **Other PyTorch versions** can draw other numbers. `tsjepa` and `tjepa` depend on an initialiser that
  PyTorch has changed.

Deliberate differences: every `fit` starts from the seed, also the second one of the same detector;
`set_score` changes the threshold together with the score; input that is not finite is an error.

Not ported: the setting `constant_channels` of jepa-od 0.13 for channels that have one value in all of
the training data. This crate has the rule that is the default there, `amplify`.

## Speed

Fit and `decision_function` of both implementations with the same options, on an Apple M3 Max with 16
cores and PyTorch 2.15 on the CPU. Series: 5,000 timestamps with 3 channels. Rows: 2,000 for training and
500 for scoring, with 10 features. Synthetic data, one run each.

| detector | fit, Python | fit, Rust | score, Python | score, Rust | AUC, Python | AUC, Rust | difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TsJepaOd`, `lejepa`, `pred` score | 4.9 s | 2.2 s | 696 ms | 147 ms | 0.932 | 0.932 | 2e-06 |
| `TsJepaOd`, `ijepa`, `pred` score | 2.3 s | 1.4 s | 710 ms | 161 ms | 0.937 | 0.937 | 4e-06 |
| `TsJepaOd`, `lewm`, `pred` score | 1.7 s | 1.3 s | 169 ms | 22 ms | 0.983 | 0.983 | 1e-06 |
| `TsJepaOd`, `vicreg`, window score | 3.6 s | 2.5 s | 678 ms | 377 ms | 0.961 | 0.961 | 2e-07 |
| `JepaOd` (default) | 13.6 s | 12.2 s | 98 ms | 21 ms | 0.597 | 0.597 | 3e-05 |
| `TJepaOd` (default) | 34.7 s | 30.2 s | 136 ms | 43 ms | 0.658 | 0.657 | 2e-01 |

`scripts/benchmark.py` makes this table. The default score of `TsJepaOd`, `multiscale`, takes longer to
fit and to score than `pred` and is not timed here; for `lejepa` on this series its ROC AUC is 0.977 in
both implementations and the scores differ by 5e-07. There is no GPU support: these networks are so
small that a GPU was several times slower than the CPU when it was tried. For large models on a GPU, use
the Python package.

## Reliability

- No `unsafe` code in this crate. Wrong input, options and files are errors, not panics.
- The result does not depend on the number of threads, and fitted detectors can be shared between threads.
- Detectors are stored as [safetensors](https://github.com/huggingface/safetensors) files with JSON
  options. Loading one runs no code from it; see [SECURITY.md](SECURITY.md).

## Which detector to use

No detector is best on every kind of data, so run a simple baseline next to it, such as `IForest` or the
`TimeSeriesOD` wrapper of pyod-rs. The [study](https://github.com/kishordgupta/jepa-od/tree/study) and the
[documentation of jepa-od](https://kishordgupta.github.io/jepa-od/) help with the choice of a score and a
version, and hold for this crate as well.

Leave `encoder_norm` at its default: a final layer normalisation on the encoder of `JepaOd`, or of the
`lejepa` version, can invert the scores of extreme inputs.

## Contributing and citing

[CONTRIBUTING.md](CONTRIBUTING.md) says how to set up the repository and what a change needs. To cite the
software, use [CITATION.cff](CITATION.cff).

## License

[BSD 2-Clause](LICENSE).
