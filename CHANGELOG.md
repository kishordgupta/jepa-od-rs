# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is `0.x`, a minor release may contain breaking changes; they are
called out under **Changed** or **Removed**.

## [Unreleased]

## [0.4.0] - 2027-01-01

The four JEPA versions of jepa-od 0.14.0.

### Added

- The four JEPA versions that jepa-od added in 0.14.0, all experimental:
  `pireg`, `atlas`, `l2wm` and `ananke`. `TsJepaOd` has 51 versions. Their
  references were made with jepa-od 0.14.0.
- `l2wm` has no Transformer and ignores `n_heads`, `n_layers`, `pred_layers`,
  `dropout` and `encoder_norm`. `ananke` needs a `d_model` that is a multiple
  of 4.

Not taken over from jepa-od 0.13.0: the setting `constant_channels`. The rule
here is the one that is its default there.

## [0.3.1] - 2026-12-27

The code is that of 0.3.0. This version brings the pages on crates.io and
docs.rs up to date.

### Added

- A link to the [demo page](https://kishordgupta.github.io/jepa-od-js/) of the
  JavaScript port jepa-od-js, which runs the time-series detector in the
  browser, in the README and in the documentation of the crate.

## [0.3.0] - 2026-12-26

The default score of `TsJepaOd` follows jepa-od 0.12.0.

### Changed

- **The default `score` of `TsJepaOd` is `multiscale`; it was `pred`.** A
  detector made without `score` gives other scores, another threshold and
  other labels than before, for every version, as in jepa-od 0.12.0. For the
  scores of 0.2.0 set `score` to `Score::Pred`, or `--set score=pred` on the
  command line. A fit takes somewhat longer. Two constants act on `pred`
  and `combined` only and need one of them to have an effect: `pred_score`
  of `intact-4od-jepa` and `phasejepa`, and `score_levels` of `scorejepa`.
  A stored detector keeps the score it was fitted with. A JSON file for
  `fit --config` without `score` now means `multiscale`.

### Fixed

- A stored detector that names one score twice among its states is refused;
  it was read.

## [0.2.0] - 2026-12-26

The ten JEPA versions that jepa-od added up to 0.12.0.

### Added

- The ten JEPA versions that jepa-od added in 0.10.0 to 0.12.0, all
  experimental: `glimpse`, `decjepa`, `strokejepa`, `tdcare`,
  `intact-4od-jepa`, `adajepa`, `rewm`, `migreg`, `apjepa` and `phasejepa`.
  Their references were made with jepa-od 0.12.0.
- `adajepa` keeps learning from the series it scores. Its scoring reads the
  windows one after the other and is slower than that of the other versions.
- `ParamValue::Text` for constants that are names, such as `pred_score` of
  `intact-4od-jepa` and `phasejepa`; on the command line, `--set
  variant_params.pred_score=action`.
- The word `auto` for a constant that a version can choose itself, in a JSON
  file and on the command line.

### Changed

- `ParamValue` has a new variant, `Text`: a `match` on it without a wildcard
  arm no longer compiles.

### Fixed

- `subjepa` with `subspace_dim` equal to `d_model`: the last direction of the
  subspace had the opposite sign of the Python package's.

Not taken over from jepa-od 0.12.0: its new default `score`, `multiscale`. The
default here is still `pred`.

## [0.1.0] - 2026-12-15

First release, a port of [jepa-od](https://github.com/kishordgupta/jepa-od)
0.9.0.

### Added

- `TsJepaOd` for time series with all 37 JEPA versions, the scores `pred`,
  `embed`, `combined`, `window` and `multiscale`, and all options of the Python
  class but `device` and `verbose`.
- `JepaOd` and `TJepaOd` for rows of features.
- The random streams of PyTorch and NumPy, so that the same seed gives the
  scores of the Python package.
- `metrics` with the nine measures of the TSB-AD benchmark and `acf_window`.
- Storing and loading of fitted detectors as safetensors files, also without
  knowing their kind (`AnyDetector`).
- The command-line program `jepa-od` (feature `cli`) with the commands `fit`,
  `score`, `evaluate`, `variants` and `defaults`.

[Unreleased]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/kishordgupta/jepa-od-rs/releases/tag/v0.1.0
