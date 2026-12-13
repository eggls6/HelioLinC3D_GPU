"""0.2.16: GPU launch-count fixes must not change results.

- grouped DBSCAN (all conflicted clusters of one split level in one pass) equals DBSCAN of each group alone,
- border points take the smallest neighbouring cluster label, on NumPy and on the CuPy stand-in alike,
- cluster splitting calls DBSCAN once per level, not once per conflicted cluster,
- the batched Jacobian of the chi^2 fit gives the per-column result.
"""
import numpy as np
import pytest

from heliolinc3d_gpu import HelioLinC, chi2, cluster, hypothesis_grid
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.synthetic import make_synthetic

from cupy_shim import make_backend, shim


def _blobs(rng, centres, n=60, s=0.01):
    return np.concatenate([rng.normal(c, s, (n, 6)) for c in centres] + [rng.uniform(-3, 3, (40, 6))])


def _partition(lab):
    """Labels as a set of member sets (label numbering is arbitrary)."""
    return {frozenset(np.flatnonzero(lab == k).tolist()) for k in np.unique(lab[lab >= 0])}


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_grouped_dbscan_equals_per_group(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    X = _blobs(rng, [0.0, 0.03, 1.0, 1.02, 5.0])          # touching blobs, as in a chained cluster
    groups = rng.integers(0, 4, len(X))                   # groups overlap in space: no pair may cross them
    ref = -np.ones(len(X), np.int64)
    nxt = 0
    for g in range(4):
        idx = np.flatnonzero(groups == g)
        sub = cluster.dbscan(Backend(False), X[idx], 0.02, 3)
        ref[idx] = np.where(sub >= 0, sub + nxt, -1)
        nxt += sub.max() + 1 if (sub >= 0).any() else 0
    lab = cluster.dbscan(Backend(False), X, 0.02, 3, groups=groups)
    assert _partition(lab) == _partition(ref)
    for g in range(4):                                    # labels never span two groups
        assert set(lab[groups == g][lab[groups == g] >= 0]).isdisjoint(lab[(groups != g) & (lab >= 0)])
    B = make_backend(monkeypatch)
    lab_gpu = B.host(cluster.dbscan(B, shim.asarray(X), 0.02, 3, groups=shim.asarray(groups)))
    assert (lab_gpu == lab).all()


def test_border_point_takes_smallest_label(monkeypatch):
    # two core chains with one border point between them, within eps of a core point of each
    a = np.array([[0.0], [0.1], [0.2]]); b = np.array([[0.6], [0.7], [0.8]])
    X = np.concatenate([a, b, [[0.4]]]) * np.ones((1, 6))
    for order in (np.arange(7), np.arange(7)[::-1]):
        lab = cluster.dbscan(Backend(False), X[order], 0.25*np.sqrt(6), 3)
        border = int(np.flatnonzero(order == 6)[0]); first = int(np.flatnonzero(order == 0)[0])
        second = int(np.flatnonzero(order == 3)[0])
        assert lab[border] == min(lab[first], lab[second])
        B = make_backend(monkeypatch)
        assert (B.host(cluster.dbscan(B, shim.asarray(X[order]), 0.25*np.sqrt(6), 3)) == lab).all()


def test_split_runs_one_dbscan_per_level(monkeypatch):
    survey = make_synthetic(n_mba=60, n_neo=0, false_per_visit=40, seed=11)
    hyps = hypothesis_grid(2.0, 3.2, 3, 0.004, 2)
    from heliolinc3d_gpu import linker
    calls = []
    real = linker.dbscan
    monkeypatch.setattr(linker, 'dbscan', lambda *a, **kw: calls.append(kw.get('groups') is not None) or real(*a, **kw))
    L = HelioLinC(survey, cr=0.03, split_levels=3)       # large radius: many chained, conflicted clusters
    res = L.run(hyps)
    assert L.stats['splits'] > 2*len(hyps)                # several conflicted clusters per hypothesis ...
    assert sum(calls) <= 3*len(hyps)*len(L.roots)         # ... but at most one grouped pass per level
    assert len(res)


def test_batched_jacobian_fit(monkeypatch):
    """refine() with the batched Jacobian recovers exact orbits, on NumPy and on the CuPy stand-in."""
    rng = np.random.default_rng(5)
    K, m = 6, 8
    S_true = np.concatenate([rng.uniform(1.8, 3.0, (K, 1))*np.array([[1, 0, 0]]),
                             np.array([[0, 0.011, 0.001]]) + rng.normal(0, 1e-4, (K, 3))], axis=1)
    ci = np.repeat(np.arange(K), m)
    t = np.tile(np.linspace(-6, 6, m), K)
    o = np.stack([np.cos(t/58), np.sin(t/58), 0*t], 1)
    u = chi2._predict(np, S_true, ci, t, o, 0.0)
    sig = np.full(len(t), np.radians(0.1/3600))
    S0 = S_true + np.concatenate([rng.normal(0, 1e-4, (K, 3)), rng.normal(0, 1e-6, (K, 3))], 1)
    S, c2, dof = chi2.refine(np, S0, ci, u, t, o, sig, 0.0, iters=30)
    assert np.all(c2/dof < 1e-6)
    assert np.allclose(S, S_true, atol=1e-7)
    make_backend(monkeypatch)
    Sg, c2g, _ = chi2.refine(shim, *(shim.asarray(a) for a in (S0, ci, u, t, o, sig)), 0.0, iters=30)
    assert np.allclose(Sg.get(), S, atol=1e-12) and np.allclose(c2g.get(), c2, rtol=1e-6, atol=1e-12)
