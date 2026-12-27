"""PPDB -> HelioLinC input conversion."""
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('astropy')
from heliolinc3d_gpu import ppdb

CSV = """diaSourceId,visit,midpointMjdTai,ra,raErr,dec,decErr,isNegative,isDipole,centroid_flag,snr,reliability,band
171193965953417301,2026111000041,61355.056312403816,340.52747,1.3e-05,-14.79039,1.2e-05,False,False,False,23.7,0.86,r
171193965953417305,2026111000041,61355.056312403816,340.57530,1.5e-06,-14.80862,1.3e-06,True,False,False,218.4,0.99,r
171193965953417399,2026111000044,61355.061753798600,340.52800,,-14.79000,,False,True,False,6.0,0.30,r
171193965953417400,2026111000044,61355.061753798600,-0.5,1e-05,-14.0,1e-05,False,False,True,9.0,0.90,r
"""


def _convert(**kw):
    df = pd.read_csv(io.StringIO(CSV), dtype={'diaSourceId': str, 'visit': str})
    return ppdb.convert(df, **kw)


def test_columns_ids_and_cuts():
    det = _convert()
    assert det.obsId.tolist() == [171193965953417301, 171193965953417399]   # negative and flagged removed
    assert det.obsId.dtype == np.int64                                       # 18 digits kept exactly
    for c in ('obsId', 'time', 'RA', 'DEC', 'night', 'station', 'x_obs', 'y_obs', 'z_obs', 'sigma_arcsec'):
        assert c in det
    assert (det.night == 61354).all()                                        # dayObs 2026-11-10
    assert det.time.iloc[0] - 61355.056312403816 == pytest.approx(32.184/86400, abs=2e-8)
    assert det.sigma_arcsec.iloc[1] == pytest.approx(0.1)                     # missing errors -> default
    assert det.sigma_arcsec.iloc[0] == pytest.approx(np.hypot(0.05, 3600*np.sqrt((1.3e-5**2 + 1.2e-5**2)/2)))
    assert len(_convert(drop_dipoles=True)) == 1
    assert len(_convert(min_reliability=0.5)) == 1
    assert len(_convert(drop_flagged=False, drop_negative=False)) == 4


def test_observer_is_rubin_in_ecliptic():
    x = ppdb.observer_positions([61355.0563, 61355.0563, 60798.0])
    assert x.shape == (3, 3) and np.allclose(x[0], x[1])
    r = np.linalg.norm(x, axis=1)
    assert np.all((r > 0.98) & (r < 1.02))
    assert np.all(np.abs(x[:, 2]) < 1e-4)                                    # ecliptic: only topocentric z


def test_obssubid_and_truth(tmp_path):
    det = _convert(product='AP-DS')
    assert det.obsSubID.iloc[0] == 'LSST-AP-DS-171193965953417301'
    truth = tmp_path / 'ss.csv'
    pd.DataFrame({'visit': ['2026111000041', '2026111000044'], 'ra': [340.52747 + 0.3/3600, 0.0],
                  'dec': [-14.79039, 0.0], 'designation': ['2026 AB1', '2026 XY9']}).to_csv(truth, index=False)
    lab = ppdb.attach_truth(det, [str(truth)], verbose=False)
    assert lab.obj.iloc[0] == '2026 AB1' and lab.obj.iloc[1] is None


def test_parquet_inputs(tmp_path):
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    df = pd.read_csv(io.StringIO(CSV), dtype={'diaSourceId': 'int64', 'visit': 'int64'})
    ref = ppdb.convert(pd.read_csv(io.StringIO(CSV), dtype={'diaSourceId': str, 'visit': str}))
    # single file, file without extension (magic bytes), lower-case column names
    df.to_parquet(tmp_path / 'a.parquet', index=False)
    df.to_parquet(tmp_path / 'part-0', index=False)
    df.rename(columns=str.lower).to_parquet(tmp_path / 'lower.parquet', index=False)
    # hive-partitioned dataset: the partition column (visit) comes back from the directory names
    pq.write_to_dataset(pa.Table.from_pandas(df, preserve_index=False), str(tmp_path / 'ds'), partition_cols=['visit'])
    for p in ('a.parquet', 'part-0', 'lower.parquet', 'ds'):
        assert ppdb.is_parquet(str(tmp_path / p))
        det = ppdb.convert_files([str(tmp_path / p)], str(tmp_path / 'out.parquet'), verbose=False)
        assert sorted(det.obsId) == sorted(ref.obsId) and det.obsId.dtype == np.int64, p
        assert sorted(det.visit.astype(np.int64)) == sorted(ref.visit.astype(np.int64)), p
    assert not ppdb.is_parquet(io.StringIO(CSV).getvalue()[:10])


def test_lowercase_csv(tmp_path):
    p = tmp_path / 'lower.csv'
    p.write_text(CSV.replace('diaSourceId', 'diasourceid').replace('midpointMjdTai', 'midpointmjdtai'))
    det = ppdb.convert_files([str(p)], str(tmp_path / 'out.csv'), verbose=False)
    assert det.obsId.tolist() == [171193965953417301, 171193965953417399]


def _daily_files(tmp_path, nights=4, per_night=300, seed=1):
    """Synthetic PPDB DiaSources, one parquet file per night, with a duplicate row across two files."""
    rng = np.random.default_rng(seed)
    d = tmp_path / 'dp2_dia'
    d.mkdir()
    frames = []
    for k in range(nights):
        n = per_night
        df = pd.DataFrame({
            'diaSourceId': 171193965953400000 + 1000*k + np.arange(n),
            'visit': 2026111000000 + 100*k + rng.integers(0, 20, n),
            'midpointMjdTai': 61355.05 + k + rng.uniform(0, 0.3, n),
            'ra': rng.uniform(340, 342, n), 'raErr': rng.uniform(1e-6, 2e-5, n),
            'dec': rng.uniform(-15, -13, n), 'decErr': rng.uniform(1e-6, 2e-5, n),
            'isNegative': rng.random(n) < 0.2, 'isDipole': rng.random(n) < 0.1,
            'centroid_flag': rng.random(n) < 0.05, 'snr': rng.uniform(5, 50, n),
            'reliability': rng.uniform(0, 1, n), 'band': 'r'})
        frames.append(df)
    frames[2] = pd.concat([frames[2], frames[1].iloc[:5]], ignore_index=True)   # duplicate obsIds
    for k, df in enumerate(frames):
        df.to_parquet(d / f'night_{k:02d}.parquet', index=False)
    return d, frames


@pytest.mark.parametrize('kind', ['files', 'directory', 'hive', 'csv'])
def test_parallel_conversion_matches_serial(tmp_path, kind):
    pytest.importorskip('pyarrow')
    d, frames = _daily_files(tmp_path)
    if kind == 'files':
        inputs = sorted(str(p) for p in d.glob('*.parquet'))
    elif kind == 'directory':
        inputs = [str(d)]
    elif kind == 'hive':
        import pyarrow as pa
        import pyarrow.parquet as pq
        allr = pd.concat(frames, ignore_index=True).assign(night=lambda x: np.floor(x.midpointMjdTai - 0.5).astype(int))
        pq.write_to_dataset(pa.Table.from_pandas(allr, preserve_index=False), str(tmp_path / 'hive'),
                            partition_cols=['night'])
        inputs = [str(tmp_path / 'hive')]
    else:
        inputs = []
        for k, df in enumerate(frames):
            df.astype({'diaSourceId': str}).to_csv(tmp_path / f'n{k}.csv', index=False)
            inputs.append(str(tmp_path / f'n{k}.csv'))
    assert len(ppdb.work_units(inputs)) == len(frames)
    kw = dict(static_nights=2, static_match='position', min_reliability=0.2)
    ser = ppdb.convert_files(inputs, str(tmp_path / 's.parquet'), verbose=False, workers=1, **kw)
    par = ppdb.convert_files(inputs, str(tmp_path / 'p.parquet'), verbose=False, workers=3, **kw)
    assert len(ser) > 0
    pd.testing.assert_frame_equal(ser, par)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / 's.parquet'), pd.read_parquet(tmp_path / 'p.parquet'))


def test_pipeline_uses_8_ppdb_workers_by_default(monkeypatch, tmp_path):
    from heliolinc3d_gpu.cli import build_parser
    a = build_parser().parse_args(['pipeline', 'x.parquet'])
    assert a.ppdb_workers == 8
    seen = {}

    class Stop(Exception):
        pass

    def fake_convert(paths, out, **k):          # records the options and ends the pipeline here
        seen.update(k)
        raise Stop

    monkeypatch.setattr(ppdb, 'convert_files', fake_convert)
    from heliolinc3d_gpu import pipeline
    for extra, want in (([], 8), (['--ppdb-args=--workers 3'], 3), (['--ppdb-workers', '2'], 2)):
        a = build_parser().parse_args(['pipeline', 'x.parquet', '-o', str(tmp_path / 'out'), *extra])
        with pytest.raises(Stop):
            pipeline.run(a)
        assert seen['workers'] == want


def test_drop_known(tmp_path):
    df = pd.read_csv(io.StringIO(CSV), dtype={'diaSourceId': str, 'visit': str})
    df['ssObjectId'] = [0, 0, 123456789, 0]                 # 0 = not associated (DP2 convention)
    df['isNegative'] = False
    df['centroid_flag'] = False
    p = tmp_path / 'in.csv'
    df.to_csv(p, index=False)
    full = ppdb.convert_files([str(p)], str(tmp_path / 'a.parquet'), verbose=False)
    kept = ppdb.convert_files([str(p)], str(tmp_path / 'b.parquet'), verbose=False, drop_known=True)
    assert len(full) == 4 and len(kept) == 3
    assert 171193965953417399 not in set(kept.obsId)
    assert ppdb.known_mask(full).sum() == 1
    assert ppdb.known_mask(pd.DataFrame({'ssObjectId': ['', '0', 'x1', None]})).tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        ppdb.known_mask(pd.DataFrame({'a': [1]}))


def test_link_drop_known(tmp_path):
    from heliolinc3d_gpu.cli import build_parser
    from heliolinc3d_gpu.synthetic import make_synthetic
    det = make_synthetic(n_mba=20, n_neo=0, false_per_visit=30, seed=2)
    known = det.obj.isin(['M00000', 'M00001', 'M00002']).to_numpy()
    det['ssObjectId'] = np.where(known, 99, 0)
    path = tmp_path / 'det.parquet'
    det.to_parquet(path)
    out = tmp_path / 'l.parquet'
    a = build_parser().parse_args(['link', str(path), '-o', str(out), '--r-min', '2', '--r-max', '3', '--n-r', '4',
                                   '--rdot-max', '0.005', '--n-rdot', '3', '--drop-known', '--device', 'cpu'])
    a.func(a)
    L = pd.read_parquet(out)
    linked = {str(i) for ids in L.obsIds for i in ids}
    assert known.sum() == 36 and len(L) >= 10 and not linked & set(det.obsId[known].astype(str))
