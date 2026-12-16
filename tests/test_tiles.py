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
