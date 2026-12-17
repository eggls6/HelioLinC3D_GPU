"""Radial Kepler equation: Sundman-regularised exact solution (default) and RK4 with window-scaled steps."""
import numpy as np
import pytest

from heliolinc3d_gpu import geometry as ge
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.constants import GM
from heliolinc3d_gpu.linker import HelioLinC, hypothesis_grid
from heliolinc3d_gpu.propagate import propagate
from heliolinc3d_gpu.synthetic import make_synthetic, evaluate


def _planar(n, seed, r=(0.3, 6.0), rdot=(-0.05, 0.05), hf=(0.05, 2.0), dt=(-400, 400)):
    rng = np.random.default_rng(seed)
    r0 = rng.uniform(*r, n); rd = rng.uniform(*rdot, n); h = rng.uniform(*hf, n)*np.sqrt(GM*r0)
    dts = rng.uniform(*dt, n)
    x = np.stack([r0, 0*r0, 0*r0], 1); v = np.stack([rd, h/r0, 0*r0], 1)
    xe, ve = propagate(np, x, v, dts, iters=60)
    re = np.linalg.norm(xe, axis=1)
    return r0, rd, h, dts, re, np.sum(xe*ve, 1)/re


def test_sundman_is_exact_for_all_conics_and_long_offsets():
    r0, rd, h, dt, re, rde = _planar(20000, 3)
    r, rdot = ge.radial_state_sundman(np, r0, rd, h, dt)
    ok = np.isfinite(r)
    assert ok.mean() > 0.9999
    assert np.abs(r - re)[ok].max() < 1e-9 and np.abs(rdot - rde)[ok].max() < 1e-11
    E = 0.5*rd**2 + 0.5*h**2/r0**2 - GM/r0
    assert (E > 0).sum() > 1000 and (E < 0).sum() > 1000          # both bound and unbound rows were tested


def test_sundman_zero_offset_and_scalars():
    r, rdot = ge.radial_state_sundman(np, 2.0, 0.01, np.sqrt(GM*2.0), np.array([0.0, 1e-6]))
    assert np.allclose(r[0], 2.0, atol=1e-15) and np.allclose(rdot[0], 0.01, atol=1e-15)


@pytest.mark.parametrize('window', [14.0, 30.0, 60.0])
def test_rk4_auto_steps_scale_with_window(window):
    n = ge.rk4_steps_for(window/2)
    assert n == max(8, int(np.ceil(window/2/ge.RK4_MAX_STEP)))
    r0, rd, h, dt, re, _ = _planar(5000, 4, r=(0.8, 4.0), rdot=(-0.02, 0.02), hf=(0.5, 1.3),
                                   dt=(-window/2, window/2))
    r, _ = ge.radial_state(np, r0, rd, h, dt, n)
    assert np.abs(r - re).max() < 1e-6


def test_radial_solve_dispatch():
    a = ge.radial_solve(np, 1.5, 0.0, np.sqrt(GM*1.5), np.array([3.0]), 'sundman')
    b = ge.radial_solve(np, 1.5, 0.0, np.sqrt(GM*1.5), np.array([3.0]), 'rk4', 8)
    assert abs(a[0][0] - 1.5) < 1e-12 and abs(b[0][0] - 1.5) < 1e-12           # circular orbit
    with pytest.raises(ValueError):
        ge.radial_solve(np, 1.5, 0.0, 1.0, np.array([3.0]), 'euler')


def test_linker_sundman_and_rk4_give_the_same_linkages():
    det = make_synthetic(n_mba=60, n_neo=8, seed=5, false_per_visit=50)
    hyps = hypothesis_grid(1.0, 3.6, 6, 0.01, 3)
    B = Backend(False)
    a = HelioLinC(det, backend=B).run(hyps)
    b = HelioLinC(det, backend=B, radial='rk4').run(hyps)
    assert HelioLinC(det, backend=B).radial == 'sundman'
    key = lambda df: sorted(tuple(sorted(o)) for o in df.obsIds)
    assert len(a) > 0 and key(a) == key(b)
    assert np.allclose(np.sort(a.chi2_red.values), np.sort(b.chi2_red.values), rtol=1e-4, atol=1e-9)   # fits start from slightly different means


def test_linker_rk4_steps_option():
    det = make_synthetic(n_mba=5, n_neo=0, nights=(0, 1, 3, 30, 59, 60), seed=6, false_per_visit=5)
    assert HelioLinC(det, backend=Backend(False), radial='rk4').rk4_steps == ge.rk4_steps_for(30.0)
    assert HelioLinC(det, backend=Backend(False), radial='rk4', rk4_steps=20).rk4_steps == 20
    with pytest.raises(ValueError):
        HelioLinC(det, backend=Backend(False), radial='kepler')
