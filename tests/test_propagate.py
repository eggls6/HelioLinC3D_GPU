"""Universal-variable propagation must stay finite and quiet for any input: wild least-squares trial states
(hyperbolic orbits at hundreds of km/s) used to overflow cosh/sinh and flood the log with RuntimeWarnings."""
import warnings

import numpy as np
import pytest

from heliolinc3d_gpu import chi2
from heliolinc3d_gpu.constants import GM
from heliolinc3d_gpu.propagate import propagate

from cupy_shim import ShimArray, shim


def _rk(x, v, dt, n=4000):
    """Fixed-step RK4 reference."""
    y = np.r_[x, v].astype(float); h = dt/n
    f = lambda y: np.r_[y[3:], -GM*y[:3]/np.linalg.norm(y[:3])**3]
    for _ in range(n):
        k1 = f(y); k2 = f(y + h/2*k1); k3 = f(y + h/2*k2); k4 = f(y + h*k3)
        y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return y[:3]


def test_hyperbolic_accuracy():
    """Strongly and mildly hyperbolic orbits, both time directions, against RK4."""
    x = np.array([[1.0, 0, 0], [2.5, 0.3, -0.1], [0.8, -0.4, 0.2], [3.0, 1.0, 0.5]])
    v = np.array([[0, 0.5, 0], [0.01, 0.015, 0.002], [-0.03, 0.02, 0.01], [0.0, 0.0145, 0.0]])
    dt = np.array([30.0, -20.0, 12.0, 40.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        xn, vn, ok = propagate(np, x, v, dt, return_ok=True)
    assert ok.all()
    for k in range(len(x)):
        np.testing.assert_allclose(xn[k], _rk(x[k], v[k], dt[k]), atol=1e-9)


def test_absurd_states_no_warnings():
    """Absurd states give NaN rows or finite results, never warnings, and do not spoil good rows."""
    x = np.array([[1.0, 0, 0]]*6)
    v = np.array([[0, 0.0172, 0], [0, 50.0, 0], [0, 1e-12, 0], [0, 0, 0], [3e3, 0, 0], [0, 0.017, 1e-3]])
    dt = np.array([7.0, 7.0, 7.0, 7.0, -7.0, 1e5])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        xn, vn, ok = propagate(np, x, v, dt, return_ok=True)
    assert ok[0] and ok[5]
    assert np.isfinite(xn[ok]).all() and np.isnan(xn[~ok]).all() and np.isnan(vn[~ok]).all()
    xs, _ = propagate(np, x[:1], v[:1], dt[:1])
    np.testing.assert_array_equal(xn[0], xs[0])


def test_refine_with_wild_start_is_quiet():
    """LM with one hopeless starting state: no warnings, the good cluster still converges."""
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(-6, 6, 20))
    o = np.c_[np.cos(0.0172*t), np.sin(0.0172*t), np.zeros_like(t)]
    S_true = np.array([2.4, 0.5, 0.1, -0.002, 0.0105, 0.0005])
    P, _ = propagate(np, np.tile(S_true[:3], (20, 1)), np.tile(S_true[3:], (20, 1)), t)
    d = P - o; u = d/np.linalg.norm(d, axis=1)[:, None]
    u = np.r_[u, u]; t2 = np.r_[t, t]; o2 = np.r_[o, o]; ci = np.r_[np.zeros(20, int), np.ones(20, int)]
    S0 = np.array([S_true + [1e-4, 0, 0, 1e-6, 0, 0], [1.0, 0, 0, 0, 40.0, 0]])
    sig = np.full(40, np.radians(0.1/3600))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        S, c2, dof = chi2.refine(np, S0, ci, u, t2, o2, sig, 0.0, iters=60)
    assert c2[0] < 1e-3


def test_propagate_on_shim_matches_numpy():
    x = np.array([[1.0, 0, 0], [1.0, 0, 0], [2.0, 0.5, 0.1]])
    v = np.array([[0, 0.5, 0], [0, 0.0172, 0], [0.001, 0.011, 0.0]])
    dt = np.array([30.0, 7.0, -12.0])
    xn, vn, ok = propagate(np, x, v, dt, return_ok=True)
    xs, vs, oks = propagate(shim, shim.asarray(x), shim.asarray(v), shim.asarray(dt), return_ok=True)
    assert isinstance(xs, ShimArray)
    np.testing.assert_array_equal(xs.get(), xn)
    np.testing.assert_array_equal(oks.get(), ok)
