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
