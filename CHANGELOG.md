# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is `0.x`, a minor release may contain breaking changes; they are
called out under **Changed** or **Removed**.

## [Unreleased]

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

[Unreleased]: https://github.com/kishordgupta/jepa-od-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kishordgupta/jepa-od-rs/releases/tag/v0.1.0
