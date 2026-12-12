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
