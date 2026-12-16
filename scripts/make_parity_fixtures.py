"""Reference scores of the Python package for tests/parity.rs.

Fits the detectors of jepa-od on small synthetic data and stores their scores,
so that the Rust tests can check that the same options and the same seed give
the same numbers. Run it with the Python package installed:

    pip install jepa-od==0.9.0 safetensors
    python scripts/make_parity_fixtures.py

The versions that made the stored files are in their metadata.
"""

import os
import platform
from pathlib import Path

import numpy as np
import pyod
import torch
from safetensors.numpy import save_file

import jepa_od
from jepa_od import JEPAOD, TJEPAOD, TSJEPAOD, VARIANTS
from jepa_od.metrics import acf_window, ts_metrics

OUT = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures'
SCORES = ('pred', 'embed', 'combined', 'window', 'multiscale')
# the options of the small detectors; tests/parity.rs has the same
TS = dict(window_size=40, patch_len=5, d_model=16, n_heads=2, batch_size=32, sigreg_slices=32)
ROWS = dict(d_model=16, n_heads=2, batch_size=32, verbose=0)


def series(n, seed):
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    x = np.stack([np.sin(0.25 * t), np.cos(0.1 * t) * 2 + 1], 1) + 0.1 * rng.randn(n, 2)
    return x


def table(n, seed):
    rng = np.random.RandomState(seed)
    a = rng.randn(n, 3)
    return np.concatenate([a, a @ rng.randn(3, 4) + 0.1 * rng.randn(n, 4)], 1)


def meta():
    return {
        'jepa-od': jepa_od.__version__,
        'torch': torch.__version__,
        'numpy': np.__version__,
        'pyod': pyod.__version__,
        'platform': platform.platform(),
    }


def read_all(clf, x):
    """Every score of a detector fitted with 'multiscale'. Timestamps without
    a score of their own, which get the threshold, are stored as NaN."""
    out = {}
    for s in SCORES:
        clf.score = s
        v = clf.decision_function(x)
        out[s] = np.where(v == clf.threshold_, np.nan, v)
    return out


def time_series():
    train, test = series(300, 0), series(90, 1)
    test[50:54] += 3.0
    out = {'train': train, 'test': test}
    for variant in VARIANTS:
        for epochs in (0, 3):
            clf = TSJEPAOD(variant=variant, epochs=epochs, score='multiscale', **TS).fit(train)
            out[f'{variant}/{epochs}/threshold'] = np.array([clf.threshold_])
            for s, v in read_all(clf, test).items():
                out[f'{variant}/{epochs}/{s}'] = v.astype(np.float32)
            print(variant, epochs, flush=True)
    options = {
        'random': dict(mask_mode='random', mask_ratio=0.5, n_mask_samples=5),
        'forecast': dict(mask_mode='forecast'),
        'mixed': dict(mask_mode='mixed', n_mask_samples=3, score_aggregation='max'),
        'recon': dict(recon_weight=0.5, encoder_norm=True, step=3),
        'dropout': dict(dropout=0.2, max_train_windows=70, train_step=1),
        'ema': dict(variant='ijepa', ema_momentum=0.9, recon_weight=0.1, random_state=7),
        'params': dict(variant='vicreg', variant_params={'cov_weight': 5.0}, grad_clip=None),
    }
    for name, kw in options.items():
        clf = TSJEPAOD(epochs=2, score='combined', **{**TS, **kw}).fit(train)
        out[f'option/{name}'] = clf.decision_function(test)
        out[f'option/{name}/threshold'] = np.array([clf.threshold_])
    save_file(out, OUT / 'time_series.safetensors', metadata=meta())


def tabular():
    train, test = table(150, 0), table(40, 1)
    test[:5] = test[:5, ::-1] * 2
    out = {'train': train, 'test': test}
    cases = {
        'jepa/0': (JEPAOD, dict(epoch_num=0)),
        'jepa/3': (JEPAOD, dict(epoch_num=3)),
        'jepa/ema': (JEPAOD, dict(epoch_num=3, target_mode='ema', criterion_name='mae')),
        'jepa/grouped': (JEPAOD, dict(epoch_num=3, max_tokens=4, recon_weight=0.3, mask_mode='block')),
        'jepa/dropout': (JEPAOD, dict(epoch_num=2, dropout=0.1, error_norm=False)),
        'tjepa/0': (TJEPAOD, dict(epoch_num=0, n_layers=2)),
        'tjepa/3': (TJEPAOD, dict(epoch_num=3, n_layers=2, dropout=0.0)),
        'tjepa/dropout': (TJEPAOD, dict(epoch_num=3, n_layers=2)),
        'tjepa/plain': (TJEPAOD, dict(epoch_num=3, n_layers=2, dropout=0.0, encoder_norm=False, n_reg_tokens=0)),
    }
    for name, (cls, kw) in cases.items():
        clf = cls(**{**ROWS, **kw}).fit(train)
        out[f'{name}/threshold'] = np.array([clf.threshold_])
        out[f'{name}/train'] = clf.decision_scores_
        for s in SCORES[:3]:
            clf.score = s
            out[f'{name}/{s}'] = clf.decision_function(test)
        print(name, flush=True)
    save_file(out, OUT / 'tabular.safetensors', metadata=meta())


def metrics():
    out = {}
    rng = np.random.RandomState(0)
    for case in range(12):
        n = [400, 250, 301][case % 3]
        label = np.zeros(n, dtype=int)
        for _ in range(1 + case % 4):
            start = rng.randint(0, n - 30)
            label[start : start + rng.randint(1, 30)] = 1
        if case % 4 == 1:
            label[:7] = 1  # an anomaly at the start
        if case % 4 == 2:
            label[-9:] = 1  # and one at the end
        score = rng.rand(n) + 0.5 * label * (rng.rand(n) < 0.5)
        if case % 3 == 2:
            score = np.round(score, 1)  # ties
        window = [10, 25, 0, 40][case % 4]
        values = ts_metrics(label, score, window=window)
        out[f'{case}/label'] = label.astype(np.float64)
        out[f'{case}/score'] = score
        out[f'{case}/window'] = np.array([float(window)])
        out[f'{case}/values'] = np.array(list(values.values()))
    for i, period in enumerate((17, 60, 350)):
        x = np.sin(2 * np.pi * np.arange(3000) / period) + 0.2 * rng.randn(3000)
        out[f'acf/{i}'] = np.append(x, float(acf_window(x)))
    save_file(out, OUT / 'metrics.safetensors', metadata=meta())


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    OUT.mkdir(parents=True, exist_ok=True)
    time_series()
    tabular()
    metrics()
