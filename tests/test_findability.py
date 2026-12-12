"""difi-style findability and scoring, Rubin SARC checks, ADES output."""
import numpy as np
import pandas as pd
import pytest

from heliolinc3d_gpu import findability as fi
from heliolinc3d_gpu import sarc
from heliolinc3d_gpu.synthetic import make_synthetic


def _obj(nights, per_night=2, dt=0.02, rate=0.2, name='A'):
    """Detections of one object moving `rate` deg/day, `per_night` detections `dt` days apart each night."""
    rows = []
    for n in nights:
        for k in range(per_night):
            t = n + 0.1 + k*dt
            rows.append({'obj': name, 'time': t, 'RA': 10 + rate*(t - nights[0]), 'DEC': 0.0, 'night': n})
    return pd.DataFrame(rows)


def test_tracklet_and_singleton_metrics():
    d = pd.concat([_obj([0, 2, 5]), _obj([0, 2], name='B'), _obj([0, 1, 2], per_night=1, name='C'),
                   _obj([0, 3, 6], rate=0.0, name='S'), _obj([0], name='FD')])
    f = fi.findable_objects(d).set_index('obj')
    assert f.findable.to_dict() == {'A': True, 'B': False, 'C': False, 'S': False}   # S never moves 1"
    assert f.loc['A', 'discovery_night'] == 5
    g = fi.findable_objects(d, metric='singletons', min_obs=3).set_index('obj')
    assert g.findable.to_dict() == {'A': True, 'B': False, 'C': True, 'S': True}
    assert not fi.findable_objects(d, window_nights=4).set_index('obj').loc['A', 'findable']


def test_sarc_findability_pattern():
    four = _obj([0, 1, 3, 4])
    three = _obj([0, 2, 4])
    three_conf = pd.concat([three, _obj([8, 12], per_night=1)])
    long3 = _obj([0, 10, 20])
    d = pd.concat([four, three.assign(obj='B'), three_conf.assign(obj='C'), long3.assign(obj='D')])
    f = fi.findable_objects(d, metric='sarc').set_index('obj')
    assert f.findable.to_dict() == {'A': True, 'B': False, 'C': True, 'D': False}
    tno = _obj(list(range(6)), per_night=1).iloc[:6]
    tno = pd.concat([tno, _obj([7], per_night=2)]).assign(obj='T')
    tno = pd.concat([tno, _obj([9], per_night=1).assign(obj='T')])        # 9 detections on 8 nights
    assert not fi.findable_objects(tno, metric='sarc').findable.iloc[0]
    assert fi.findable_objects(tno.assign(a_au=42.0), metric='sarc').findable.iloc[0]


def test_classify_linkages():
    det = pd.DataFrame({'obsId': range(10), 'obj': ['A']*6 + ['B', 'FD', 'A', 'A']})
    res = pd.DataFrame({'obsIds': [np.arange(6), np.r_[0:6, 7], np.r_[0:4, 6, 7], np.r_[0:3]]})
    L = fi.classify_linkages(det, res)
    assert L.pure.tolist() == [True, False, False, True]
    assert L.contaminated.tolist() == [False, True, False, False]
    assert L.mixed.tolist() == [False, False, True, False]
    assert L.found.tolist() == [True, True, False, False]          # 3 detections < min_obs
    f = fi.findable_objects(pd.DataFrame({'obj': ['A', 'B'], 'time': [0.0, 0.0], 'RA': [0.0, 0.0],
                                          'DEC': [0.0, 0.0], 'night': [0, 0]}), metric='singletons', min_obs=1,
                            min_nights=1)
    s = fi.summarize(f, L)
    assert s.loc[0, 'found'] == 1 and s.loc[0, 'findable'] == 2


def test_mpc_prefit():
    assert sarc.mpc_prefit(np.array([0, .1, 1, 1.1, 2, 2.1]), np.array([0, 0, 1, 1, 2, 2]))[1].startswith('MPC: arc')
    assert sarc.mpc_prefit(np.array([0, .1, 5, 5.1, 20, 20.1]), np.array([0, 0, 5, 5, 20, 20]))[1].startswith('MPC: 3')
    assert sarc.mpc_prefit(np.array([0, 3, 3.1, 6]), np.array([0, 3, 3, 6]))[1].startswith('MPC: arc starts')
    assert sarc.mpc_prefit(np.array([0, .1, 3, 3.1, 6]), np.array([0, 0, 3, 3, 6]))[0]


@pytest.fixture(scope='module')
def linked():
    from heliolinc3d_gpu import HelioLinC, hypothesis_grid
    det = make_synthetic(n_mba=30, n_neo=0, false_per_visit=20, seed=4)
    res = HelioLinC(det).run(hypothesis_grid(1.8, 3.6, 8, 0.004, 3))
    return det, res[res.chi2_red < 10].reset_index(drop=True)


def test_sarc_check_and_ades(linked, tmp_path):
    pytest.importorskip('astropy')
    from heliolinc3d_gpu import ades
    det, res = linked
    chk = sarc.check_linkages(det, res, sigma='linker')
    assert chk.sarc_ok.sum() > 0 and (chk.sarc_unique <= chk.sarc_ok).all()
    lab = det.set_index('obsId').obj
    objs = [set(lab.loc[list(i)]) for i in chk.submit_obsIds[chk.sarc_unique]]
    assert all(len(o) == 1 for o in objs) and len(set().union(*objs)) == len(objs)   # pure, one per object
    det = det.assign(raErr=0.05/3600, decErr=0.04/3600, ra_dec_Cov=0.0, psfMag=21.5, psfMagErr=0.1, band='r',
                     obsSubID=pd.array([f'LSST-AP-DS-{i}' if i % 7 else None for i in det.obsId], dtype='string'))
    rows = ades.write_ades(tmp_path / 'x.psv', det, chk[chk.sarc_unique], 'A. Astronomer', 'Example U.',
                           prefix='QQ', start=35)
    text = (tmp_path / 'x.psv').read_text().splitlines()
    assert text[0] == '# version=2022' and '! mpcCode X05' in text
    assert rows.trkSub.iloc[0] == 'QQ00000Z' and all(len(t) == 8 for t in rows.trkSub)
    assert '<NA>' not in set(rows.obsSubID) and '' in set(rows.obsSubID)
    assert rows.band.iloc[0] == 'Lr' and rows.rmsRA.iloc[0] == f'{np.hypot(0.05, 0.01):.4f}'
    assert rows.obsTime.str.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z').all()
    assert text[text.index(next(t for t in text if t.startswith('trkSub'))) + 1].count('|') == 14
