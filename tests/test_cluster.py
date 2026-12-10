"""Grid-hash DBSCAN gives the same partition as scikit-learn."""
import numpy as np
import pytest

from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.cluster import dbscan


@pytest.mark.parametrize('eps', [0.002, 0.01])
def test_dbscan_matches_sklearn(eps):
    skl = pytest.importorskip('sklearn.cluster')
    rng = np.random.default_rng(1)
    bg = rng.uniform(0, 1, (20000, 6))*np.array([3, 3, 3, 0.1, 0.1, 0.1])
    cl = np.repeat(rng.uniform(0, 3, (500, 6)), 5, axis=0) + rng.normal(0, 3e-4, (2500, 6))
    X = np.vstack([bg, cl])
    a = dbscan(Backend(False), X, eps, 3)
    b = skl.DBSCAN(eps=eps, min_samples=3).fit(X).labels_
    part = lambda lab: {frozenset(np.flatnonzero(lab == k)) for k in np.unique(lab[lab >= 0])}
    assert part(a) == part(b)
    assert np.array_equal(a < 0, b < 0)
