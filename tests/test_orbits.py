"""Orbit export: elements from states, and the find_orb, GRSS and layup inputs."""
import json

import numpy as np
import pandas as pd

from heliolinc3d_gpu import orbits
from heliolinc3d_gpu.constants import GM

from test_submit import _det, _links


def _state(a, e, i, node, peri, M):
    """Heliocentric ecliptic state from elements (angles in degrees), elliptic."""
    i, node, peri, M = np.radians([i, node, peri, M])
    E = M
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e ** 2)
    r = p / (1 + e * np.cos(nu))
    po = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    vo = np.sqrt(GM / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    cO, sO, ci, si, cw, sw = np.cos(node), np.sin(node), np.cos(i), np.sin(i), np.cos(peri), np.sin(peri)
    R = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si, cw * si, ci]])
    return R @ po, R @ vo


def test_elements_roundtrip():
    rows = []
    cases = [(2.6, 0.08, 7.3, 52.2, 236.7, 70.4), (1.2, 0.5, 25.0, 300.0, 10.0, 200.0), (40.0, 0.2, 3.0, 1.0, 90.0, 5.0)]
    for c in cases:
        r, v = _state(*c)
        rows.append(dict(x=r[0], y=r[1], z=r[2], vx=v[0], vy=v[1], vz=v[2], epoch=61000.0))
    el = orbits.elements(pd.DataFrame(rows))
    for k, (a, e, i, node, peri, M) in enumerate(cases):
        assert np.isclose(el.a[k], a) and np.isclose(el.e[k], e) and np.isclose(el.i[k], i)
        assert np.isclose(el.node[k], node) and np.isclose(el.peri[k], peri) and np.isclose(el.M[k], M)
        assert np.isclose(el.q[k], a * (1 - e))
        n = np.degrees(np.sqrt(GM / a ** 3))
        assert np.isclose((61000.0 - el.tp[k]) * n % 360, M)


def test_hyperbolic():
    el = orbits.elements(pd.DataFrame([dict(x=1.0, y=0, z=0, vx=0, vy=1.5 * np.sqrt(GM), vz=0, epoch=61000.0)]))
    assert el.e[0] > 1 and el.a[0] < 0 and np.isclose(el.q[0], 1.0) and np.isclose(el.tp[0], 61000.0)


def _linkages():
    det = _det()
    L = _links(det)
    r, v = _state(2.6, 0.08, 7.3, 52.2, 236.7, 70.4)
    for c, x in zip(orbits.STATE, np.r_[r, v]):
        L[c] = x
    L['epoch'], L['chi2'], L['dof'], L['chi2_red'] = 61356.1, 3.0, 8, 0.4
    return det, L


def test_export(tmp_path):
    det, L = _linkages()
    orb = orbits.export(str(tmp_path), det, L, prefix='AA')
    assert list(orb.trkSub) == ['AA000000', 'AA000001'] and np.allclose(orb.a, 2.6)
    # find_orb: one run per linkage with its state
    sh = (tmp_path / 'find_orb' / 'run_find_orb.sh').read_text().splitlines()
    runs = [s for s in sh if s.startswith('run AA')]
    assert len(runs) == 2 and runs[0].endswith(',TDB"') and '"JD2461356.6' in runs[0]
    assert (tmp_path / 'find_orb' / 'obs' / 'AA000001.psv').read_text().count('AA000001') == 6
    assert 'AA000000' not in (tmp_path / 'find_orb' / 'obs' / 'AA000001.psv').read_text()
    # GRSS: XML per linkage that pandas reads flat (standard-library parser: lxml is not a dependency),
    # and cometary initial orbits in radians
    x = pd.read_xml(tmp_path / 'grss' / 'AA000000.xml', parser='etree')
    assert len(x) == 6 and set(x.provID) == {'AA000000'} and {'obsTime', 'ra', 'dec', 'rmsRA', 'stn'} <= set(x)
    init = json.loads((tmp_path / 'grss' / 'initial_orbits.json').read_text())
    assert set(init['AA000000']) == {'t', 'e', 'q', 'tp', 'om', 'w', 'i'}
    assert np.isclose(init['AA000000']['i'], np.radians(7.3))
    compile((tmp_path / 'grss' / 'fit_grss.py').read_text(), 'fit_grss.py', 'exec')
    # layup: guess rows in CART format keyed by trkSub
    g = pd.read_csv(tmp_path / 'layup' / 'guess.psv', sep='|')
    assert list(g.trkSub) == ['AA000000', 'AA000001'] and set(g.FORMAT) == {'CART'} and (g.flag == 0).all()
    assert {'x', 'xdot', 'epochMJD_TDB', 'csq', 'ndof', 'niter'} <= set(g)
