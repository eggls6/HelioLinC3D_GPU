"""Distant objects (Centaurs, giant-planet Trojans, TNOs): the clustering radius must grow with range."""
import numpy as np
import pandas as pd
import pytest

from heliolinc3d_gpu import HelioLinC
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.constants import C_AU_DAY
from heliolinc3d_gpu.linker import _radius_scale, hypothesis_grid
from heliolinc3d_gpu.propagate import propagate
from heliolinc3d_gpu.synthetic import _earth, _elements_to_state, _to_radec


def _tnos(n=12, seed=3):
    """Plutino-like objects near opposition, 8 nights over 15 days, two visits 36 min apart, 0.1" noise."""
    rng = np.random.default_rng(seed)
    tref = 61000.0
    E0 = _earth(tref, tref)
    X, V = [], []
    while sum(len(x) for x in X) < n:
        m = 200000
        x, v = _elements_to_state(rng.uniform(39.2, 39.6, m), rng.uniform(0.1, 0.25, m),
                                  np.abs(rng.normal(0, np.radians(5), m)), *rng.uniform(0, 2*np.pi, (3, m)))
        d = (x - E0)/np.linalg.norm(x - E0, axis=1)[:, None]
        k = np.flatnonzero(d @ (E0/np.linalg.norm(E0)) > np.cos(np.radians(5)))
        X.append(x[k]); V.append(v[k])
    X, V = np.vstack(X)[:n], np.vstack(V)[:n]
    rows, sig = [], np.radians(0.1/3600)
    for nid, dn in enumerate(np.arange(0, 16, 2.0)):
        for k in range(2):
            t = tref - 7 + dn + 0.025*k
            o = _earth(t, tref)
            P, _ = propagate(np, X, V, np.full(n, t - tref))
            for _ in range(2):
                P, _ = propagate(np, X, V, t - tref - np.linalg.norm(P - o, axis=1)/C_AU_DAY)
            ra, de = _to_radec(P - o)
            de = de + np.degrees(rng.normal(0, sig, n))
            ra = ra + np.degrees(rng.normal(0, sig, n))/np.cos(np.radians(de))
            D = pd.DataFrame(dict(obj=[f'P{i}' for i in range(n)], time=t, RA=ra, DEC=de, night=nid, station=0))
            D[['x_obs', 'y_obs', 'z_obs']] = o
            rows.append(D)
    det = pd.concat(rows, ignore_index=True)
    det.insert(0, 'obsId', np.arange(len(det)))
    return det


def _found(det, **kw):
    L = HelioLinC(det, backend=Backend(False), cr=0.002, batch_pairs=None,
                  tracklet_kw=dict(ratemax_deg=0.15), **kw)
    res = L.run(hypothesis_grid(30, 50, 6, 0.0, 1), chi2_iters=30)
    if not len(res):
        return 0, 0
    obj = det.set_index('obsId').obj
    pure = [next(iter(s)) for s in (set(obj.loc[list(ids)]) for ids in res.obsIds) if len(s) == 1]
    return len(set(pure)), len(res) - len(pure)


def test_radius_scale_modes():
    assert _radius_scale(True, 0.1) == _radius_scale('down', 0.1) == 0.1
    assert _radius_scale('down', 40.0) == 1.0 and _radius_scale('range', 40.0) == 40.0
    assert _radius_scale(False, 40.0) == _radius_scale('off', 0.1) == 1.0
    with pytest.raises(ValueError):
        HelioLinC(_tnos(2), backend=Backend(False), rho_scaled_radius='up')


def test_range_scaled_radius_links_tnos():
    """At 40 au the arrows of one object spread over ~0.01 au (0.1" noise times range), far more than cr; the
    default radius (capped at cr) finds few of them, 'range' finds all, with a small v_inf allowance for the
    velocity noise of 36-minute tracklets."""
    det = _tnos()
    n_down, _ = _found(det)
    n_range, impure = _found(det, rho_scaled_radius='range', vinf_max=10*0.000577548)
    assert n_range == 12 and impure == 0
    assert n_down < n_range
