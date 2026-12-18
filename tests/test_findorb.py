"""find_orb runner, fit judgement and the PPDB-to-find_orb pipeline, offline with a stand-in `fo`."""
import json
import os
import stat
import sys

import numpy as np
import pandas as pd

from heliolinc3d_gpu import findorb, pipeline
from heliolinc3d_gpu.cli import build_parser

from test_submit import _det, _links, _fake_jpl

FAKE_FO = '''#!{py}
"""Stand-in for find_orb's fo: writes total.json into the -O directory. Objects named in $FAKE_FO_BAD get a large
RMS."""
import json, os, sys
obs, out, vec = sys.argv[1], None, None
for i, x in enumerate(sys.argv):
    if x == '-O':
        out = sys.argv[i + 1]
    if x.startswith('-v'):
        vec = x[2:]
assert os.path.isfile(os.path.join(os.environ['HOME'], '.find_orb', 'environ.def'))
name = os.path.basename(obs)[:-4]
bad = name in os.environ.get('FAKE_FO_BAD', '').split()
n = sum(1 for l in open(obs) if l.strip() and l[0] not in '#!' and 'permID' not in l and 'trkSub' not in l.split('|')[0])
el = {{'a': 2.5, 'e': 0.1, 'e sigma': 0.01, 'i': 5.0, 'q': 2.25, 'H': 17.0, 'rms_residual': 1.5 if bad else 0.05,
      'weighted_rms_residual': 0.8, 'p_NEO': 0.0, 'MOIDs': {{'Earth': 1.2}},
      'epoch': float(vec.split(',')[0][2:]) if vec else 2461356.6}}
res = [dict(dRA=0.03, dDec=-0.04, incl=1) for _ in range(n)]
js = {{'num': 1, 'ids': [name], 'objects': {{name: {{'elements': el, 'observations': dict(
    count=n, used=n, earliest_used=2461355.6, latest_used=2461357.6, residuals=res)}}}}}}
json.dump(js, open(os.path.join(out, 'total.json'), 'w'))
print('fake fo', name)
'''


def _fake_fo(tmp_path, bad=False):
    fo = tmp_path / 'bin' / 'fo'
    fo.parent.mkdir(parents=True)
    fo.write_text(FAKE_FO.format(py=sys.executable))
    fo.chmod(fo.stat().st_mode | stat.S_IEXEC)
    data = tmp_path / 'share' / 'findorb' / 'data'
    data.mkdir(parents=True)
    (data / 'environ.def').write_text('# fake\n')
    return str(fo)


def _linkages(det):
    L = _links(det)
    L['chi2_red'] = [0.5, 0.8]
    L['n_obs'] = [len(i) for i in L.obsIds]
    L['n_nights'] = 3
    for c, v in zip(('x', 'y', 'z', 'vx', 'vy', 'vz'), (2.5, 0.3, -0.2, -0.001, 0.01, 0.001)):
        L[c] = v
    L['epoch'] = 61356.1
    return L


def test_locate(tmp_path):
    fo = _fake_fo(tmp_path)
    path, data = findorb.locate(fo)
    assert path == fo and data.endswith(os.path.join('share', 'findorb', 'data'))
    try:
        findorb.locate(str(tmp_path / 'nothing'))
        assert False
    except FileNotFoundError as e:
        assert 'find-orb install' in str(e)


def test_fit_and_judge(tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FO_BAD', 'HL000001')
    fo = _fake_fo(tmp_path)
    det = _det()
    L = _linkages(det)
    out = tmp_path / 'fo'
    out.mkdir()
    tab = findorb.fit(det, L, str(out), fo, workers=2, log=lambda s: None)
    assert list(tab.trkSub) == ['HL000000', 'HL000001'] and tab.fo_ok.all() and (tab.fo_n_outliers == 0).all()
    assert (tab.fo_count == 6).all() and np.allclose(tab.fo_max_resid, 0.05)
    assert np.isclose(tab.fo_arc_days[0], 2.0)
    j = findorb.judge(tab)
    assert list(j.fo_pass) == [True, False] and j.fo_reason[1] == 'rms>0.3'
    assert findorb.judge(tab, max_rms=2.0).fo_pass.all()
    assert findorb.judge(tab.assign(fo_e=[1.5, 0.1]), max_rms=2.0).fo_reason[0] == 'e>=1'
    # unbound but unconstrained (e = 1.5 +- 0.4): passes
    assert findorb.judge(tab.assign(fo_e=[1.5, 0.1], fo_e_sigma=[0.4, 0.01]), max_rms=2.0).fo_pass.all()
    assert findorb.judge(tab.assign(fo_e=[1.5, 0.1]), max_rms=2.0, max_e=None).fo_pass.all()
    assert findorb.judge(tab.assign(fo_n_outliers=[2, 0])).fo_reason[0] == 'outliers>0.1'
    # the bad fit (RMS 1.5" > 1") was retried from find_orb's own orbit, the good one was not
    assert list(tab.fo_start) == ['linker', 'linker']
    assert (out / 'out' / 'HL000001' / 'restart' / 'total.json').exists()
    assert not (out / 'out' / 'HL000000' / 'restart').exists()
    # a second call reuses the finished fits
    tab2 = findorb.fit(det, L, str(out), fo, workers=2, log=lambda s: None)
    assert tab2.drop(columns='fo_error').equals(tab.drop(columns='fo_error'))
    # worker homes are removed; per-object output stays
    assert not [d for d in os.listdir(out) if d.startswith('fo_homes_')]
    assert (out / 'out' / 'HL000000' / 'total.json').exists() and (out / 'find_orb.csv').exists()


def test_parse_missing(tmp_path):
    assert findorb.parse_output(str(tmp_path), 'X') == {'fo_ok': False}
    (tmp_path / 'total.json').write_text('{"objects": {"X": {"elements": {}, "observations": {}}}}')
    assert findorb.parse_output(str(tmp_path), 'X') == {'fo_ok': False}


def test_ppdb_labels():
    det = _det()
    L = _links(det)
    det['obj'] = det.obj.map({0: '2001 AB', 1: np.nan})
    names, frac = pipeline.ppdb_labels(det, L)
    assert names == ['2001 AB', ''] and frac == [1.0, 0.0]
    det.loc[det.index[:2], 'obj'] = 'other'
    names, frac = pipeline.ppdb_labels(det, L)
    assert names == ['', ''] and np.isclose(frac[0], 4 / 6)
    assert pipeline.ppdb_labels(det.drop(columns='obj'), L)[0] == ['', '']


def test_pipeline_offline(tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FO_BAD', 'HL000001')
    fo = _fake_fo(tmp_path)
    det = _det()
    det_path = str(tmp_path / 'det.parquet')
    det.drop(columns='obj').to_parquet(det_path)
    out = tmp_path / 'run'
    out.mkdir()
    # pre-made linkages: the pipeline skips linking when linkages.parquet exists
    from heliolinc3d_gpu.cli import write_result
    write_result(_linkages(det), str(out / 'linkages.parquet'))
    a = build_parser().parse_args(['pipeline', '--detections', det_path, '-o', str(out), '--fo', fo])
    logs = []
    rep, summ = pipeline.run(a, log=logs.append, fetch=_fake_jpl(det))
    assert any('[link]' in s and 'skipped' in s for s in logs)
    # object 0 is known to JPL with a good fit; object 1 is unknown with a bad fit
    assert list(rep['class']) == ['known', 'rejected']
    assert summ['classes']['known'] == 1 and summ['classes']['rejected'] == 1 and summ['fo_reasons'] == {'rms>0.3': 1}
    for f in ('report.csv', 'known.csv', 'new.csv', 'rejected.csv', 'summary.json', 'identification.csv'):
        assert (out / f).exists()
    assert not (out / 'new.psv').exists()
    # re-run: everything cached; a looser RMS limit only changes the judgement
    a = build_parser().parse_args(['pipeline', '--detections', det_path, '-o', str(out), '--fo', fo,
                                   '--max-rms', '2', '--no-identify'])
    logs = []
    rep, summ = pipeline.run(a, log=logs.append, fetch=lambda *x: 1 / 0)
    assert any('[find_orb] reusing' in s for s in logs)
    assert list(rep['class']) == ['known', 'new']
    psv = (out / 'new.psv').read_text()
    assert 'HL000001' in psv and 'HL000000' not in psv
    # redo identification without JPL: object 0 now new too
    a = build_parser().parse_args(['pipeline', '--detections', det_path, '-o', str(out), '--fo', fo,
                                   '--max-rms', '2', '--no-identify', '--redo', 'identify'])
    rep, summ = pipeline.run(a, log=lambda s: None)
    assert list(rep['class']) == ['new', 'new']


def test_pipeline_no_linkages(tmp_path):
    """0 linkages (as written by link when nothing is found): empty reports, no find_orb, no crash."""
    det = _det()
    det_path = str(tmp_path / 'det.parquet')
    det.drop(columns='obj').to_parquet(det_path)
    out = tmp_path / 'run'
    out.mkdir()
    pd.DataFrame().to_parquet(out / 'linkages.parquet')
    a = build_parser().parse_args(['pipeline', '--detections', det_path, '-o', str(out), '--fo', '/nonexistent/fo',
                                   '--no-install'])
    rep, summ = pipeline.run(a, log=lambda s: None)
    assert len(rep) == 0 and summ['linkages'] == 0 and summ['fitted'] == 0
    for f in ('report.csv', 'known.csv', 'new.csv', 'rejected.csv', 'summary.json'):
        assert (out / f).exists()
    assert len(pd.read_csv(out / 'report.csv')) == 0
