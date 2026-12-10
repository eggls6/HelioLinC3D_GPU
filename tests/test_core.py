"""Propagation and radial-motion accuracy."""
import numpy as np
import pytest

from heliolinc3d_gpu import geometry as ge
from heliolinc3d_gpu.constants import GM
from heliolinc3d_gpu.propagate import propagate


def _states(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)); x *= (rng.uniform(0.5, 5, n)/np.linalg.norm(x, axis=1))[:, None]
    vc = np.sqrt(GM/np.linalg.norm(x, axis=1))
    v = rng.normal(size=(n, 3)); v *= (vc*rng.uniform(0.2, 1.8, n)/np.linalg.norm(v, axis=1))[:, None]  # incl. hyperbolic
    return x, v, rng.uniform(-20, 20, n)


def test_propagate_vs_spice():
    sp = pytest.importorskip('spiceypy')
    x, v, dt = _states()
    xp_, vp_ = propagate(np, x, v, dt)
    ref = np.array([sp.prop2b(GM, np.r_[x[i], v[i]], dt[i]) for i in range(len(dt))])
    assert np.abs(ref[:, :3] - xp_).max() < 1e-10
    assert np.abs(ref[:, 3:] - vp_).max() < 1e-12


def test_propagate_round_trip_and_energy():
    x, v, dt = _states(seed=1)
    x1, v1 = propagate(np, x, v, dt)
    x2, v2 = propagate(np, x1, v1, -dt)
    assert np.abs(x2 - x).max() < 1e-10
    en = lambda x, v: 0.5*np.sum(v*v, 1) - GM/np.linalg.norm(x, axis=1)
    assert np.abs(en(x1, v1) - en(x, v)).max() < 1e-12


def test_radial_motion_vs_kepler():
    x, v, dt = _states(seed=2)
    dt = np.clip(dt, -8, 8)
    r0 = np.linalg.norm(x, axis=1); rd0 = np.sum(x*v, 1)/r0; h = np.linalg.norm(np.cross(x, v), axis=1)
    rr = ge.radial_motion(np, r0, rd0, h, dt, nsteps=8)
    xq, _ = propagate(np, x, v, dt)
    assert np.abs(rr - np.linalg.norm(xq, axis=1)).max() < 1e-6


def test_sphere_intercept_roots():
    u = np.array([[1.0, 0, 0]]); o = np.array([[-1.0, 0, 0]])
    assert np.allclose(ge.sphere_intercept(np, u, o, 0.5, 1), 1.5)
    assert np.allclose(ge.sphere_intercept(np, u, o, 0.5, -1), 0.5)
    assert np.isnan(ge.sphere_intercept(np, -u, o, 0.5, 1)).all()     # looking away: no intercept
