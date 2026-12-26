"""Compare this crate with the Python package on the same data.

Both fit the same detectors with the same options and seed, one after the
other, and score the same test data. The table has the times, the ROC AUC of
both, and the largest difference between their scores in standard deviations.

    pip install jepa-od==0.12.0
    python scripts/benchmark.py
"""

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from jepa_od import JEPAOD, TJEPAOD, TSJEPAOD

ROOT = Path(__file__).resolve().parent.parent

# name, detector, data, options with the names of this crate
CASES = [
    ('TsJepaOd, lejepa, pred score', 'ts', 'series', {'score': 'pred'}),
    ('TsJepaOd, ijepa, pred score', 'ts', 'series', {'variant': 'ijepa', 'score': 'pred'}),
    ('TsJepaOd, lewm, pred score', 'ts', 'series', {'variant': 'lewm', 'score': 'pred'}),
    ('TsJepaOd, vicreg, window score', 'ts', 'series', {'variant': 'vicreg', 'score': 'window'}),
    ('JepaOd (default)', 'jepa', 'rows', {}),
    ('TJepaOd (default)', 'tjepa', 'rows', {}),
]


def make_data():
    rng = np.random.RandomState(0)
    t = np.arange(10000)
    x = np.stack([np.sin(0.21 * t), np.cos(0.053 * t) + 0.3 * np.sin(0.7 * t), np.sin(0.013 * t)], 1)
    x += 0.1 * rng.randn(*x.shape)
    test, label = x[5000:].copy(), np.zeros(5000, int)
    for s in range(300, 4800, 500):  # short level shifts and stretches of noise
        if s % 1000 == 300:
            test[s : s + 20, 0] += 1.0
            label[s : s + 20] = 1
        else:
            test[s : s + 60, 1] = rng.randn(60)
            label[s : s + 60] = 1
    a = rng.randn(2500, 4)
    r = np.concatenate([a, a @ rng.randn(4, 6) + 0.1 * rng.randn(2500, 6)], 1)
    q, outlier = r[2000:].copy(), np.zeros(500, int)
    q[::10, 5] = rng.permutation(q[:, 5])[:50]  # usual values that do not fit to the row
    outlier[::10] = 1
    return {'series': (x[:5000], test, label), 'rows': (r[:2000], q, outlier)}


def run_python(detector, options, train, test):
    cls = {'ts': TSJEPAOD, 'jepa': JEPAOD, 'tjepa': TJEPAOD}[detector]
    clf = cls(**options, **({} if detector == 'ts' else {'verbose': 0}))
    start = time.perf_counter()
    clf.fit(train)
    middle = time.perf_counter()
    scores = clf.decision_function(test)
    return middle - start, time.perf_counter() - middle, scores


def main():
    data = make_data()
    with tempfile.TemporaryDirectory() as tmp:
        for name, (train, test, _) in data.items():
            np.savetxt(f'{tmp}/{name}_train.csv', train, delimiter=',', fmt='%.17g')
            np.savetxt(f'{tmp}/{name}_test.csv', test, delimiter=',', fmt='%.17g')
        cases = [dict(name=n, detector=d, data=x, options=o) for n, d, x, o in CASES]
        Path(tmp, 'cases.json').write_text(json.dumps(cases))
        command = ['cargo', 'run', '--quiet', '--release', '--example', 'benchmark', tmp]
        out = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    rust = {r['name']: r for r in map(json.loads, out.splitlines())}

    print(f'{platform.platform()}, {os.cpu_count()} cores, torch {torch.__version__}', file=sys.stderr)
    print('| detector | fit, Python | fit, Rust | score, Python | score, Rust | AUC, Python | AUC, Rust | difference |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, detector, x, options in CASES:
        train, test, label = data[x]
        fit, score, s = run_python(detector, options, train, test)
        r = rust[name]
        got = np.array(r['scores'])
        off = np.abs(got - s).max() / s.std()
        auc = [roc_auc_score(label, v) for v in (s, got)]
        print(
            f'| {name} | {fit:.1f} s | {r["fit"]:.1f} s | {score * 1000:.0f} ms | {r["score"] * 1000:.0f} ms '
            f'| {auc[0]:.3f} | {auc[1]:.3f} | {off:.0e} |',
            flush=True,
        )


if __name__ == '__main__':
    main()
