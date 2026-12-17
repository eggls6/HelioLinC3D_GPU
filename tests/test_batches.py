import numpy as np
import pandas as pd

from heliolinc3d_gpu import HelioLinC
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.linker import auto_batch_pairs
from heliolinc3d_gpu.synthetic import make_synthetic


def _key(df):
    return sorted(tuple(sorted(x)) for x in df.obsIds)


def test_batched_tracklets_give_same_linkages():
    det = make_synthetic(n_mba=40, n_neo=4, false_per_visit=50, seed=5)
    hyps = [(r, rd) for r in (1.5, 2.2, 2.8) for rd in (-0.005, 0.0, 0.005)]
    full = HelioLinC(det, backend=Backend(False), batch_pairs=0)
    small = HelioLinC(det, backend=Backend(False), batch_pairs=37)
    assert full.nbatches == 1 and small.nbatches > 3
    a, b = full.run(hyps, chi2_iters=20), small.run(hyps, chi2_iters=20)
    assert len(a) > 10 and _key(a) == _key(b)
    assert full.stats['arrows_adm'] == small.stats['arrows_adm']


def test_auto_batch_on_cpu():
    assert auto_batch_pairs(Backend(False)) == 10_000_000


def test_one_pass_for_both_roots_keeps_candidate_order(monkeypatch, capsys):
    """Several batches: both roots come from one pass over the batches, with the same candidates in the same order
    as a single batch; HELIOLINC_PROFILE prints one line per hypothesis."""
    monkeypatch.setenv('HELIOLINC_PROFILE', '1')
    det = make_synthetic(n_mba=40, n_neo=4, false_per_visit=50, seed=6)
    full = HelioLinC(det, backend=Backend(False), batch_pairs=0)
    small = HelioLinC(det, backend=Backend(False), batch_pairs=53)
    for h in ((1.4, -0.004), (2.5, 0.0)):
        a, b = full.link_hypothesis(*h), small.link_hypothesis(*h)
        assert [c[0].tolist() for c in a] == [c[0].tolist() for c in b] and len(a) > 0
    err = capsys.readouterr().err
    assert err.count('[profile]') == 4 and 'waiting for host reads' in err
    assert small.stats['t_batches'] > 0


def test_rate_index_gives_same_candidates_and_skips_work():
    """The rate index streams only blocks of tracklets that can pass the speed pre-selection, in stored order:
    identical candidate lists (same order) as streaming every batch, and fewer tracklets at large r."""
    import heliolinc3d_gpu.linker as lk
    det = make_synthetic(n_mba=60, n_neo=6, false_per_visit=400, seed=8)
    old = lk.RATE_BLOCK
    lk.RATE_BLOCK = 16                       # small blocks, so that a small test field has many
    try:
        plain = HelioLinC(det, backend=Backend(False), batch_pairs=97, rate_index=False)
        index = HelioLinC(det, backend=Backend(False), batch_pairs=97, rate_index=True)
        assert plain.nbatches > 3
        for h in ((0.9, 0.0), (1.4, -0.004), (2.5, 0.0), (3.8, 0.01)):
            a, b = plain.link_hypothesis(*h), index.link_hypothesis(*h)
            assert [c[0].tolist() for c in a] == [c[0].tolist() for c in b]
            assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
        assert index.stats['arrows_eval'] == plain.stats['arrows_eval']
        assert index.stats['arrows_adm'] == plain.stats['arrows_adm']
        assert index.stats['streamed'] < plain.stats['streamed']
    finally:
        lk.RATE_BLOCK = old


def test_rate_index_auto_is_off_on_cpu():
    det = make_synthetic(n_mba=10, n_neo=0, false_per_visit=20, seed=9)
    L = HelioLinC(det, backend=Backend(False), batch_pairs=50)
    assert not L._use_rate_index()


def test_rate_index_beyond_2_31_tracklets(monkeypatch):
    """0.3.9 refused windows with 2**31 or more tracklets (DP2 has ~3e9 per 14-night window). Only detection
    indices and positions inside a batch are stored in 32 bits, so the tracklet count must not matter; with
    64-bit storage the candidates are the same."""
    import heliolinc3d_gpu.linker as lk
    assert lk._index_dtype(2**31 - 1) == np.int32 and lk._index_dtype(2**31) == np.int64
    det = make_synthetic(n_mba=30, n_neo=3, false_per_visit=200, seed=11)
    a = HelioLinC(det, backend=Backend(False), batch_pairs=97, rate_index=True)
    b = HelioLinC(det, backend=Backend(False), batch_pairs=97, rate_index=True)
    b.p_host = _BigLen(b.p_host)                     # pretend the window holds 3e9 tracklets
    monkeypatch.setattr(lk, '_index_dtype', lambda n: np.int64)
    for h in ((1.4, -0.004), (2.5, 0.0)):
        x, y = a.link_hypothesis(*h), b.link_hypothesis(*h)
        assert [c[0].tolist() for c in x] == [c[0].tolist() for c in y] and len(x) > 0
    assert b._ri[0][1].dtype == np.int64


class _BigLen:
    """Array wrapper whose len() reports 3e9 while indexing reaches the real array."""
    def __init__(self, a):
        self._a = a

    def __len__(self):
        return 3_000_000_000

    def __getitem__(self, k):
        return self._a[k]

    def __getattr__(self, k):
        return getattr(self._a, k)
