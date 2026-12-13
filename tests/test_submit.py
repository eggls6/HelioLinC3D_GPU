"""Submission pipeline pieces, offline: JPL identification, X05 report check, ADES batches and the ssp-vet check."""
import numpy as np
import pandas as pd
import pytest

from heliolinc3d_gpu import ades, identify, x05


def _det():
    rows = []
    oid = 0
    for v, t in ((101, 61355.10), (102, 61356.10), (103, 61357.10)):
        for k, (ra, dec) in enumerate(((10.0, -5.0), (10.5, -5.2))):
            for j in range(2):                       # two detections per exposure per object, 1e-4 deg apart
                oid += 1
                rows.append(dict(obsId=oid, visit=v, time=t, midpointMjdTai=t + j * 1e-6, RA=ra + 0.01 * v + 1e-4 * j,
                                 DEC=dec, night=int(t), raErr=1e-5, decErr=1e-5, ra_dec_Cov=0.0, psfMag=22.0,
                                 psfMagErr=0.1, band='r', obsSubID=f'LSST-AP-DS-{oid}', obj=k))
    return pd.DataFrame(rows)


def _links(det):
    return pd.DataFrame({'obsIds': [det.obsId[det.obj == k].values for k in (0, 1)]})


def _fake_jpl(det, offset_arcsec=0.3):
    """sb_ident answers with object '12345 Testa (2001 AB)' near object 0, nothing near object 1."""
    def fetch(url, p):
        from astropy.time import Time
        t = Time(p['obs-time'].replace('_', 'T'), scale='utc').tai.mjd
        d = det[(det.obj == 0) & (np.abs(det.midpointMjdTai - t) < 1e-3)].iloc[0]
        ra = (d.RA + offset_arcsec / 3600 / np.cos(np.radians(d.DEC))) / 15.0
        h, m = int(ra), int((ra % 1) * 60)
        s = ((ra * 60) % 1) * 60
        a = abs(d.DEC)
        dd, dm, ds = int(a), int((a % 1) * 60), ((a * 60) % 1) * 60
        return {'fields_second': ['Object name', 'Astrometric RA (hh:mm:ss)', 'Astrometric Dec (dd mm\'ss")',
                                  'Dist. from center RA (")', 'Dist. from center Dec (")',
                                  'Dist. from center Norm (")', 'Visual magnitude (V)', 'RA rate ("/h)',
                                  'Dec rate ("/h)'],
                'data_second_pass': [['12345 Testa (2001 AB)', f'{h:02d}:{m:02d}:{s:06.3f}',
                                      f'-{dd:02d} {dm:02d}\'{ds:05.2f}"', '0', '0', '0', '21.5', '10', '-3']]}
    return fetch


def test_split_name():
    assert identify.split_name('4205 David Hughes (1985 YP)') == ('4205', '1985 YP')
    assert identify.split_name('(2021 QZ27)') == ('', '2021 QZ27')
    assert identify.split_name('129391 (1319 T-2)') == ('129391', '1319 T-2')
    assert identify.split_name('P/2019 LD2 (ATLAS)') == ('', 'P/2019 LD2')


def test_covering_exposures():
    det = _det()
    ch, sets = identify.covering_exposures(det, _links(det), per_link=2)
    assert len(ch) == 2 and all(len(s & set(ch)) == 2 for s in sets)


def test_identify(tmp_path):
    det = _det()
    out, log = identify.identify(det, _links(det), cache_dir=str(tmp_path), fetch=_fake_jpl(det), per_link=3)
    assert out.known.tolist() == [True, False]
    assert out.known_designation[0] == '2001 AB' and out.known_number[0] == '12345'
    assert out.known_sep_arcsec[0] < 0.5 and out.known_checked[0] == 3
    # cached: no fetch needed the second time
    out2, _ = identify.identify(det, _links(det), cache_dir=str(tmp_path), fetch=lambda *a: 1 / 0, per_link=3)
    assert out2.known.tolist() == [True, False]
    # too far away: not identified
    out3, _ = identify.identify(det, _links(det), fetch=_fake_jpl(det, 5.0))
    assert not out3.known.any()


class _FakeSBX(x05.SBX):
    def __init__(self):
        super().__init__(post=lambda b: None)

    def submissions(self, stn='X05', start=None, end=None):
        return pd.DataFrame({'submission_id': ['2026-11-30T00:00:00.000_A', '2026-09-01T00:00:00.000_B'],
                             'earliest_obs': pd.to_datetime(['2026-11-01', '2026-02-01']),
                             'latest_obs': pd.to_datetime(['2026-11-30', '2026-03-01'])})

    def query(self, sql):
        if 'submission_objects' in sql:
            d = ['2026-11-30T00:00:00.000_A|2001 AB', '2026-09-01T00:00:00.000_B|2001 AB', '1999-01-01_C|2001 AB']
        else:
            d = ['2001 AB|F51']
        return pd.DataFrame({'designation': d})


def test_x05_check():
    det = _det()
    links, _ = identify.identify(det, _links(det), fetch=_fake_jpl(det))
    out, subs = x05.check_linkages(links, det, client=_FakeSBX())
    assert out.x05_reported.tolist() == [True, False]
    assert out.x05_same_dates.tolist() == [True, False]
    assert out.discovery_stn[0] == 'F51'
    out, _ = x05.check_linkages(links, det, since='2026-10-01', client=_FakeSBX())
    assert out.x05_submissions[0] == '2026-11-30T00:00:00.000_A'


def test_vet_and_batches(tmp_path):
    det = _det()
    rows = ades.ades_rows(det, _links(det), 'obsIds', 'AA')
    chk = ades.verify_rows(rows, det)
    assert chk.ok.all() and (chk.matched_by == 'obsSubID').all() and chk.dpos_arcsec.max() < 0.01
    # without obsSubID, by time and position
    r2 = rows.copy()
    r2['obsSubID'] = ''
    chk = ades.verify_rows(r2, det)
    assert chk.ok.all() and (chk.matched_by == 'time+position').all() and chk.dt_s.abs().max() < 1e-3
    # a moved row makes the whole batch fail
    r2.loc[3, 'ra'] = f'{float(r2.ra[3]) + 1 / 3600:.7f}'
    with pytest.raises(ValueError, match='match no catalogue detection'):
        ades.write_batches(str(tmp_path / 'b.psv'), r2, ades.header('A', 'B'), det)
    assert not (tmp_path / 'b.psv').exists()
    # batches of whole objects
    head = ades.header('A', 'B')
    paths = ades.write_batches(str(tmp_path / 'c.psv'), rows, head, det, max_objects=1)
    assert [p.split('/')[-1] for p in paths] == ['c_001.psv', 'c_002.psv']
    one = open(paths[0]).read()
    assert one.startswith('# version=2022') and 'AA000001' not in one
    paths = ades.write_batches(str(tmp_path / 'd.psv'), rows, head, det)
    assert paths == [str(tmp_path / 'd.psv')]
    big = len(open(paths[0]).read().encode())
    paths = ades.write_batches(str(tmp_path / 'e.psv'), rows, head, det, max_bytes=big - 100)
    assert len(paths) == 2 and all(len(open(p).read().encode()) <= big - 100 for p in paths)


def test_designated_rows():
    det = _det()
    rows = ades.ades_rows(det, _links(det), 'obsIds', designations=[('12345', ''), ('', '2026 XY1')])
    assert list(rows.columns[:2]) == ['permID', 'provID'] and 'trkSub' not in rows
    assert set(rows.permID) == {'12345', ''} and set(rows.provID) == {'', '2026 XY1'}
    lines = ades.to_psv(rows)
    assert lines[0].startswith('permID|provID')
