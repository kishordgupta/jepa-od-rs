# Releasing

Releases are cut from `main` by pushing a version tag. The
[release workflow](.github/workflows/release.yml) then runs the tests,
publishes the crate to crates.io and creates the GitHub release.

## One-time setup

1. **First publish.** crates.io needs a crate to exist before trusted
   publishing can be configured for it, so publish `0.1.0` by hand. Do steps
   1–5 of the checklist below, then, from a clean checkout of the merged
   commit:

   ```bash
   cargo login
   cargo publish --locked
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

   The release workflow sees that `0.1.0` is already on crates.io, skips the
   publish step and creates the GitHub release.
2. **Trusted publishing.** On crates.io, open the crate's *Settings → Trusted
   Publishing* and add a GitHub publisher: repository `kishordgupta/jepa-od-rs`,
   workflow `release.yml`, environment `release`. No API token is stored in
   the repository.
3. **Environment.** In the GitHub repository settings, open the `release`
   environment (GitHub creates it on the first release run) and, ideally,
   require a reviewer so a pushed tag cannot publish without approval.

## Release checklist

1. Make sure CI is green on `main`.
2. Update `version` in `Cargo.toml` and run `cargo check` so `Cargo.lock`
   follows.
3. In `CHANGELOG.md`, rename `[Unreleased]` to the new version with today's
   date, add a fresh empty `[Unreleased]`, and update the link references at
   the bottom.
4. Update `version` and `date-released` in `CITATION.cff`. For the first release,
   replace the Git address in the install section of `README.md` by the version.
5. Open a pull request with these changes and merge it.
6. Tag the merge commit and push the tag:

   ```bash
   git tag -a v0.2.0 -m "v0.2.0"
   git push origin v0.2.0
   ```

The workflow refuses to publish if the tag does not match the `Cargo.toml`
version or the changelog has no section for it. A published version cannot be
overwritten; if something is wrong, yank it with `cargo yank` and release a
patch version.
