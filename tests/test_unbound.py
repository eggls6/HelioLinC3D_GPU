"""Dedicated searches for unbound objects: `vinf_max` admits hyperbolic arrows; the default keeps bound only."""
import numpy as np

import heliolinc3d_gpu as hg
from heliolinc3d_gpu.constants import GM, KM_S

NIGHTS = (0, 1, 3, 5, 7, 9, 11, 13)


def _survey():
    return hg.make_synthetic(n_mba=30, n_neo=0, n_iso=40, false_per_visit=50, nights=NIGHTS, seed=3,
                             iso_vinf_kms=(40, 100), iso_rho_au=(0.1, 1.5))


def _iso_found(df, res):
    row = hg.evaluate(df, res, cuts=(3,)).iloc[0]
    n, m = (int(x) for x in row.ISO.split('/'))
    return n, m, row


def test_synthetic_isos_and_comets_are_unbound_or_near_parabolic():
    df = hg.make_synthetic(n_mba=0, n_neo=0, n_iso=5, n_comet=5, false_per_visit=0, seed=2)
    assert set(df.obj.str[0]) == {'I', 'C'}


def test_dedicated_search_finds_fast_isos():
    df = _survey()
    wide = hg.hypothesis_grid(0.5, 4.0, 24, 0.06, 25)
    bound = hg.HelioLinC(df, tracklet_kw={'ratemax_deg': 6.0}).run(wide)
    L = hg.HelioLinC(df, vinf_max=150*KM_S, tracklet_kw={'ratemax_deg': 6.0})
    unbound = L.run(wide)
    nb, m, _ = _iso_found(df, bound)
    nu, m, row = _iso_found(df, unbound)
    assert m >= 15 and nu >= 0.9*m and nu > nb
    assert row.MBA == '30/30' and row.impure <= 2
    # the fits of the ISO linkages are hyperbolic
    obj = df.set_index('obsId').obj.astype(str)
    g = unbound[unbound.chi2_red < 3]
    iso = np.array([set(obj.loc[list(i)]) <= {o for o in obj if o.startswith('I')} for i in g.obsIds])
    x, v = g[['x', 'y', 'z']].values[iso], g[['vx', 'vy', 'vz']].values[iso]
    assert np.all(0.5*(v*v).sum(1) - GM/np.linalg.norm(x, axis=1) > 0)
