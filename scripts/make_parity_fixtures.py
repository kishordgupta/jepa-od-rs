"""Reference scores of the Python package for tests/parity.rs.

Fits the detectors of jepa-od on small synthetic data and stores their scores,
so that the Rust tests can check that the same options and the same seed give
the same numbers. Run it with the Python package installed:

    pip install jepa-od==0.14.0 safetensors
    python scripts/make_parity_fixtures.py [part ...]

The parts are ``time_series``, ``late``, ``v014``, ``tabular`` and
``metrics``; all of them without an argument. ``time_series`` holds the 37
versions of jepa-od 0.9.0 and was made with that release; ``late`` holds the
ten versions added up to 0.12.0 and was made with that one; ``v014`` holds
the four versions of 0.14.0. The versions that made the stored files are in
their metadata.
"""

import os
import platform
import sys
from pathlib import Path

import numpy as np
import pyod
import torch
from safetensors.numpy import save_file

import jepa_od
from jepa_od import JEPAOD, TJEPAOD, TSJEPAOD, VARIANTS
from jepa_od.metrics import acf_window, ts_metrics

# the versions of jepa-od 0.9.0 and those up to 0.12.0; the later ones are in files of their own
N_FIRST = 37
N_LATE = 47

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


def fit_version(out, name, train, test, **options):
    """Fit one version and store its threshold and all its scores under ``name``."""
    clf = TSJEPAOD(score='multiscale', **{**TS, **options}).fit(train)
    out[f'{name}/threshold'] = np.array([clf.threshold_])
    for s, v in read_all(clf, test).items():
        out[f'{name}/{s}'] = v.astype(np.float32)
    print(name, flush=True)
    return clf


def time_series():
    train, test = series(300, 0), series(90, 1)
    test[50:54] += 3.0
    out = {'train': train, 'test': test}
    for variant in VARIANTS[:N_FIRST]:
        for epochs in (0, 3):
            fit_version(out, f'{variant}/{epochs}', train, test, variant=variant, epochs=epochs)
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


def late():
    """The versions added after jepa-od 0.9.0 and up to 0.12.0, with the data of ``time_series``."""
    from jepa_od._regs import rotated_orthogonal_frame

    train, test = series(300, 0), series(90, 1)
    test[50:54] += 3.0
    out = {}
    for variant in VARIANTS[N_FIRST:N_LATE]:
        for epochs in (0, 3):
            fit_version(out, f'{variant}/{epochs}', train, test, variant=variant, epochs=epochs)
    # constants that change the score or the network
    options = {
        'intact-action': dict(variant='intact-4od-jepa', variant_params={'pred_score': 'action'}),
        'phase-paper': dict(variant='phasejepa', variant_params={'pred_score': 'paper'}),
        'ada-two-steps': dict(variant='adajepa', step=3, variant_params={'adapt_steps': 2, 'buffer': 3}),
        'migreg-subspaces': dict(variant='migreg', variant_params={'subspace_dim': 4, 'n_bases': 2}),
        'tdcare-gap': dict(variant='tdcare', variant_params={'gap': 3, 'hard_share': 0.5}),
        'decjepa-always': dict(variant='decjepa', variant_params={'p_corrupt': 1.0, 'dec_layers': 1}),
        'glimpse-norm': dict(variant='glimpse', patch_len=4, encoder_norm=True, pred_layers=2),
        'apjepa-pair': dict(variant='apjepa', variant_params={'reg_weight': 1.0, 'pair_weight': 100.0}),
    }
    for name, kw in options.items():
        fit_version(out, f'option/{name}', train, test, epochs=2, **kw)
    # the frames of MIGReg: bases side by side, in float64
    for d in range(1, 9):
        for n_bases in (2, 4):
            out[f'frame/{d}/{n_bases}'] = rotated_orthogonal_frame(d, n_bases).numpy().reshape(-1)
    save_file(out, OUT / 'late.safetensors', metadata=meta())


def v014():
    """The four versions of jepa-od 0.14.0, with the data of ``time_series``."""
    train, test = series(300, 0), series(90, 1)
    test[50:54] += 3.0
    out = {}
    for variant in VARIANTS[N_LATE:]:
        for epochs in (0, 3):
            fit_version(out, f'{variant}/{epochs}', train, test, variant=variant, epochs=epochs)
    # constants that change the loss, the network or the rollouts
    options = {
        'pireg-weights': dict(
            variant='pireg', sigreg_slices=5, variant_params={'reg_weight': 8.0, 'cov_weight': 0.25}
        ),
        'atlas-plain': dict(variant='atlas', variant_params={'relational_weight': 0.0}),
        'atlas-relational': dict(variant='atlas', variant_params={'reg_weight': 0.5, 'relational_weight': 2.0}),
        'l2wm-operator': dict(
            variant='l2wm', d_model=18, variant_params={'rank': 6, 'n_op_heads': 4, 'history': 2, 'rollout': 3}
        ),
        'l2wm-long': dict(variant='l2wm', lr=5e-3, variant_params={'history': 1, 'rollout': 20}),
        'ananke-rollout': dict(
            variant='ananke', variant_params={'rollout': 2, 'radial_weight': 1.0, 'ref_batch': 32}
        ),
        'ananke-long': dict(variant='ananke', encoder_norm=True, lr=5e-3, variant_params={'rollout': 30}),
        # long enough for the two rates of the log radii to move apart
        'ananke-rates': dict(variant='ananke', lr=2e-2, epochs=8, variant_params={'radial_weight': 4.0}),
    }
    for name, kw in options.items():
        fit_version(out, f'option/{name}', train, test, **{'epochs': 2, **kw})
    save_file(out, OUT / 'v014.safetensors', metadata=meta())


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
    parts = {'time_series': time_series, 'late': late, 'v014': v014, 'tabular': tabular, 'metrics': metrics}
    for part in sys.argv[1:] or parts:
        parts[part]()
