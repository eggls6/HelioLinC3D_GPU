import numpy as np
import pandas as pd

from heliolinc3d_gpu.motion import sky_motion, min_motion_cut


def _det(rates, n=12, sigma=0.1, seed=0):
    """Linear tracks: rate [arcsec/h] each, 4 detections on each of 3 nights."""
    rng = np.random.default_rng(seed)
    rows, links = [], []
    k = 0
    for j, v in enumerate(rates):
        t = np.repeat([0.0, 1.0, 2.0], n // 3) + np.tile(np.linspace(0, 0.05, n // 3), 3)
        ra0, dec0 = 30.0 + 2 * j, -10.0 + j
        dra = v * t * 24 / 3600 / np.cos(np.radians(dec0)) * 0.6
        ddec = v * t * 24 / 3600 * 0.8
        ids = []
        for i in range(n):
            rows.append(dict(obsId=k, time=60000.0 + t[i], night=int(t[i]), sigma_arcsec=sigma,
                             RA=ra0 + dra[i] + rng.normal(0, sigma) / 3600 / np.cos(np.radians(dec0)),
                             DEC=dec0 + ddec[i] + rng.normal(0, sigma) / 3600))
            ids.append(k)
            k += 1
        links.append(np.array(ids))
    return pd.DataFrame(rows), pd.DataFrame({'obsIds': links, 'n_obs': [n] * len(rates)})


def test_rates_recovered():
    det, L = _det([0.0, 0.05, 1.0, 30.0])
    mo = sky_motion(L, det)
    r, s = mo.motion_arcsec_h.values, mo.motion_sigma_arcsec_h.values
    assert np.all(np.abs(r[1:] - [0.05, 1.0, 30.0]) < 5 * s[1:])
    assert r[0] < 5 * s[0]
    assert np.all((s > 0) & (s < 0.01))


def test_cut_is_off_by_default_and_optional():
    det, L = _det([0.0, 0.002, 0.5, 20.0])
    out, n = min_motion_cut(L, det, None)
    assert n == 0 and len(out) == 4 and 'motion_arcsec_h' in out
    out, n = min_motion_cut(L, det, 0.05)
    assert n == 2 and np.all(out.motion_arcsec_h > 0.4)


def test_poorly_measured_slow_linkage_kept():
    det, L = _det([0.02], sigma=3.0)                 # 3" errors: rate error ~0.05"/h
    out, n = min_motion_cut(L, det, 0.05, nsigma=3)
    assert n == 0 and len(out) == 1


def test_missing_detections_and_empty():
    det, L = _det([1.0])
    L2 = pd.DataFrame({'obsIds': [np.array([0, 1]), np.array([999, 998, 997])], 'n_obs': [2, 3]})
    mo = sky_motion(L2, det)
    assert mo.isna().all().all()
    out, n = min_motion_cut(L.iloc[:0], det, 0.05)
    assert n == 0 and len(out) == 0


def test_cli_default_is_005_and_zero_disables():
    from heliolinc3d_gpu.cli import build_parser
    p = build_parser()
    assert p.parse_args(['link', 'd.csv']).min_motion == 0.05
    assert p.parse_args(['motion', 'd.csv', 'l.csv', '-o', 'x.csv']).min_motion == 0.05
    det, L = _det([0.0, 1.0])
    out, n = min_motion_cut(L, det, 0)
    assert n == 0 and len(out) == 2
