import heliolinc3d_gpu.linker as lk
from heliolinc3d_gpu import HelioLinC, hypothesis_grid
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.synthetic import make_synthetic

from cupy_shim import make_backend


def _objects(det, df):
    obj = det.set_index('obsId').obj
    out = set()
    for ids in df[df.chi2_red < 10].obsIds:
        labs = set(obj.loc[list(ids)])
        if len(labs) == 1:
            out.add(labs.pop())
    return out


def _run(det, hyps, backend, max_arrows=None):
    L = HelioLinC(det, backend=backend)
    L.max_arrows = max_arrows
    return L, L.run(hyps, chi2_iters=30)


def test_tiled_clustering_finds_the_same_objects():
    det = make_synthetic(n_mba=40, n_neo=4, false_per_visit=50, seed=5)
    hyps = hypothesis_grid(1.2, 3.6, 6, 0.01, 3)
    _, ref = _run(det, hyps, Backend(False))
    for cap in (60, 20):
        L, res = _run(det, hyps, Backend(False), cap)
        assert L.stats['tiles'] > 0
        assert _objects(det, res) == _objects(det, ref) and len(_objects(det, ref)) > 30


def test_out_of_memory_in_clustering_falls_back_to_tiles(monkeypatch):
    det = make_synthetic(n_mba=30, n_neo=2, false_per_visit=30, seed=3)
    hyps = hypothesis_grid(1.5, 3.6, 4, 0.006, 3)
    _, ref = _run(det, hyps, Backend(False))
    real = lk.dbscan

    def small_device(B, X, *a, **k):
        if X.shape[0] > 150 and 'groups' not in k:
            raise MemoryError('pretend out of memory')
        return real(B, X, *a, **k)
    monkeypatch.setattr(lk, 'dbscan', small_device)
    L, res = _run(det, hyps, make_backend(monkeypatch))
    assert L.stats['tiles'] > 0 and L.stats['skipped'] == 0
    assert _objects(det, res) == _objects(det, ref)


def _pile_linker(det, n_pile=4000, max_pairs=200_000, backend=None):
    """Linker whose arrows get a dense pile of n_pile copies of one arrow, far from the others."""
    import numpy as np
    L = HelioLinC(det, backend=backend or Backend(False), rho_scaled_radius='off')
    real, xp = L._arrows, L.xp

    def piled(r0, rdot0, root):
        a = real(r0, rdot0, root)
        if a is None:
            return a
        sel, X3, V3, rho = a
        rng = np.random.default_rng(0)
        P = X3[:1] + xp.asarray(np.array([5.0, 0, 0]) + rng.normal(0, 1e-7, (n_pile, 3)))
        rep = xp.asarray(np.zeros(n_pile, np.int64))
        return (xp.concatenate([sel, sel[rep]]), xp.concatenate([X3, P]), xp.concatenate([V3, V3[rep]]),
                xp.concatenate([rho, rho[rep]]))
    L._arrows = piled
    L.max_pairs = max_pairs
    return L


def test_dense_pile_is_dropped_not_recursed():
    import time
    from heliolinc3d_gpu.cluster import hot_cells
    import numpy as np
    X = np.r_[np.zeros((500, 6)) + 1e-9*np.arange(500)[:, None], np.random.default_rng(1).uniform(0, 1, (300, 6))]
    hot = hot_cells(np, X, 0.01, 100)
    assert hot[:500].all() and not hot[500:].any()
    det = make_synthetic(n_mba=40, n_neo=0, false_per_visit=50, seed=5)
    ref = HelioLinC(det, backend=Backend(False), rho_scaled_radius='off').link_hypothesis(2.5, 0.0)
    L = _pile_linker(det)
    t = time.time()
    got = L.link_hypothesis(2.5, 0.0)
    assert time.time() - t < 30
    assert L.stats['hot_arrows'] >= 4000 and L.stats['tiles'] < 10
    key = lambda c: tuple(sorted(np.asarray(c[0]).tolist()))
    assert len(ref) > 10 and {key(c) for c in got} == {key(c) for c in ref}


def test_dense_pile_on_gpu_path(monkeypatch):
    import numpy as np
    det = make_synthetic(n_mba=30, n_neo=0, false_per_visit=30, seed=3)
    ref = HelioLinC(det, backend=Backend(False), rho_scaled_radius='off').link_hypothesis(2.5, 0.0)
    L = _pile_linker(det, n_pile=3000, backend=make_backend(monkeypatch))
    got = L.link_hypothesis(2.5, 0.0)
    key = lambda c: tuple(sorted(np.asarray(c[0]).tolist()))
    assert L.stats['hot_arrows'] >= 3000 and {key(c) for c in got} == {key(c) for c in ref}
