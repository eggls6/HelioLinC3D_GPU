"""Array-only connected components (the GPU path without pylibcugraph), checked against SciPy."""
import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components

from heliolinc3d_gpu import cluster
from heliolinc3d_gpu.backend import Backend


def _same_partition(a, b):
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    pairs = set(zip(ia.ravel().tolist(), ib.ravel().tolist()))
    return len(pairs) == len(set(ia.ravel().tolist())) == len(set(ib.ravel().tolist()))


def test_edge_components_matches_scipy():
    rng = np.random.default_rng(0)
    for n, m in [(1, 0), (10, 0), (50, 30), (2000, 1500), (2000, 4000), (5000, 20000)]:
        i, j = rng.integers(0, n, m), rng.integers(0, n, m)
        lab = cluster.edge_components(np, n, i, j)
        g = sps.coo_matrix((np.ones(m), (i, j)), shape=(n, n))
        ref = connected_components(g, directed=False)[1]
        assert _same_partition(lab, ref), (n, m)
    # a long chain in reverse order needs many hook rounds
    n = 3000
    lab = cluster.edge_components(np, n, np.arange(n - 1)[::-1], np.arange(1, n)[::-1])
    assert (lab == 0).all()


def test_dbscan_without_cugraph_path():
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0, 0.01, (200, 6)), rng.normal(1, 0.01, (150, 6)), rng.uniform(-5, 5, (50, 6))])
    B = Backend(False)
    ref = cluster.dbscan(B, X, 0.05, 3)
    B.gpu, B.has_cugraph = True, False          # force the array-only components on NumPy
    lab = cluster.dbscan(B, X, 0.05, 3)
    assert (lab == ref).all()
