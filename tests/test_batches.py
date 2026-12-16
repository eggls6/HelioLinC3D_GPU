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
