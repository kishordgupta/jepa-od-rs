# Contributing to jepa-od-rs

Bug reports, parity fixes, documentation and speed-ups are welcome. By taking
part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs and parity gaps:** open an issue with a small reproduction. The README
  lists the differences from the Python package that are expected.
- **New JEPA versions** go into [jepa-od](https://github.com/kishordgupta/jepa-od)
  first and are ported from there, so that the two packages stay comparable.
- **API changes:** open an issue first so the design can be agreed before you
  write the code.
- **Security problems:** do not open a public issue. See
  [SECURITY.md](SECURITY.md).

## Checks

You need a stable Rust toolchain at or above the `rust-version` in
[Cargo.toml](Cargo.toml). CI runs these on every pull request:

```bash
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

If you change dependencies, also run `cargo deny check`
([cargo-deny](https://github.com/EmbarkStudios/cargo-deny)).

## How the code is laid out

| path | contents |
|---|---|
| `src/rng.rs` | the random streams of PyTorch and NumPy, and the batch order of a `DataLoader` |
| `src/nn/` | parameters, their binding to an autodiff graph, layers, optimiser |
| `src/masks.rs`, `src/regs.rs` | masks; losses and regularisers |
| `src/variants/` | network, loss and score of every JEPA version, behind the trait `Version` |
| `src/train.rs` | the training loop and the parallel scoring |
| `src/detectors/` | the public detectors: options, calibration, scores |
| `src/persist.rs` | stored detectors |
| `src/metrics.rs` | evaluation measures |
| `tests/parity.rs` | comparison with the Python package |

Parameters live on the host under the names of the Python `state_dict`. A
training step copies them into a new graph, so the optimiser and the moving
averages are plain loops over vectors.

## Parity with the Python package

The same seed has to give the same scores. That pins down more than the
formulas: tensors must be created in the order in which PyTorch creates them, a
loss must draw its random numbers in the order of the Python code, and draws
that Python makes and throws away have to be made here too.

The references in `tests/fixtures` come from the Python package. Make them anew
when it changes, and say with which version in the changelog:

```bash
pip install jepa-od==0.14.0 safetensors
python scripts/make_parity_fixtures.py v014
```

The script takes the parts to make: `time_series` (the 37 versions of jepa-od
0.9.0, made with that release), `late` (the ten versions added up to 0.12.0,
made with that one), `v014` (the four versions of 0.14.0), `tabular` and
`metrics`. The versions of a new release of the Python package go into a part
of their own, so that the older references stay as they are.

Do not raise a tolerance in `tests/parity.rs` to make a test pass. The versions
with a larger one have a reason next to it that was checked against the Python
package.

## Guidelines

- **Errors, not panics.** Invalid input, options and files return an error.
  `expect` is for what the code itself guarantees, and says so.
- **No `unsafe`.** The crate forbids it.
- **No dependence on threads.** A result must not change with their number.
- **Tests.** A bug fix needs a test that fails without the fix.
- **Docs.** Public items need a doc comment. User-visible changes need an entry
  under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
- **Timings.** Use `scripts/benchmark.py` for a claim about speed.

## Compatibility policy

- **Versioning:** [Semantic Versioning](https://semver.org). While the version
  is `0.x`, breaking changes bump the minor version.
- **Options** can be added to the configuration structs in a minor release; use
  `..Default::default()`.
- **Stable JEPA versions** keep their names and constants, and their scores for
  a fixed seed change only with a notice in the changelog. Experimental versions
  can change or go in a minor release.
- **Stored detectors** have a format number. A release reads the format that it
  writes; a change of the format is noted in the changelog.
- **Minimum supported Rust version:** the `rust-version` in `Cargo.toml`, set by
  burn. Raising it is not a breaking change, but is noted in the changelog.

## Licence

Contributions are accepted under the project's [BSD 2-Clause licence](LICENSE).
