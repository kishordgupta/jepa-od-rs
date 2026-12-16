# Security Policy

## Supported versions

Security fixes are made on the latest released `0.x` version and on `main`.

## Reporting a vulnerability

Please do not report security problems in public issues or pull requests.

Use GitHub's private reporting instead: open the repository's
[Security tab](https://github.com/kishordgupta/jepa-od-rs/security/advisories/new)
and choose **Report a vulnerability**. Include:

- the affected version or commit,
- a description of the problem and its impact,
- a minimal reproduction if you have one.

You can expect an acknowledgement within 7 days. Once a fix is ready, a patched
release and a GitHub security advisory are published, with credit to the
reporter unless they prefer otherwise.

## Scope

In scope are panics, memory exhaustion and non-termination that crafted input
can trigger through the public API, and vulnerable dependencies.

**Stored detectors** may come from someone else. Loading one runs no code from
the file. The sizes in its header are compared with the tensors that it holds
before memory is allocated for them, and every tensor is checked for its shape
and for finite values. A file that gets past these checks and makes the crate
panic or allocate far more than its own size is a vulnerability.

**Data and options** are the caller's own. A detector with a large window or
a large model needs the memory that these options ask for.

The random numbers of this crate follow PyTorch and NumPy and are predictable.
They are not for cryptography.

The crate forbids `unsafe` code, and its dependencies are checked against the
[RustSec advisory database](https://rustsec.org) every week.
