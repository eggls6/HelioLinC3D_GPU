"""rho_min: arrows with a detection closer than rho_min to the observer are dropped (near-observer hypotheses)."""
import numpy as np

from heliolinc3d_gpu.linker import HelioLinC, hypothesis_grid
from heliolinc3d_gpu.synthetic import make_synthetic, evaluate


def _det():
    return make_synthetic(n_mba=60, n_neo=8, false_per_visit=150, seed=11)


def test_rho_min_zero_is_the_default_and_changes_nothing():
    det = _det()
    a = HelioLinC(det).link_hypothesis(2.5, 0.0)
    b = HelioLinC(det, rho_min=0.0).link_hypothesis(2.5, 0.0)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x['dets'] if isinstance(x, dict) else x[0]),
                              np.asarray(y['dets'] if isinstance(y, dict) else y[0]))


def test_rho_min_drops_near_observer_arrows_only():
    det = _det()
    hy = hypothesis_grid(0.5, 8, 34, 0.02, 9)
    r, rd = hy[73]                  # r = 0.98 au, rdot = -0.015: r(t) crosses the observer's distance (1 au here)
    L0, L1 = HelioLinC(det), HelioLinC(det, rho_min=0.05)
    L0.link_hypothesis(r, rd); L1.link_hypothesis(r, rd)
    assert 0 < L1.stats['arrows_adm'] < L0.stats['arrows_adm']
    # a main-belt hypothesis has every detection far beyond 0.02 au: identical arrows
    M0, M1 = HelioLinC(det), HelioLinC(det, rho_min=0.05)
    M0.link_hypothesis(2.5, 0.0); M1.link_hypothesis(2.5, 0.0)
    assert M0.stats['arrows_adm'] == M1.stats['arrows_adm']


def test_rho_min_keeps_synthetic_recovery():
    det = _det()
    hy = hypothesis_grid(0.8, 4.0, 12, 0.02, 5)
    e0 = evaluate(det, HelioLinC(det).run(hy))
    e1 = evaluate(det, HelioLinC(det, rho_min=0.02).run(hy))
    assert e1.equals(e0)
