import multiprocessing as mp

import numpy as np

from heliolinc3d_gpu import hypothesis_grid
from heliolinc3d_gpu.backend import Backend, parse_gpus
from heliolinc3d_gpu.synthetic import make_synthetic
from heliolinc3d_gpu.tracklets import rate_band_edges, split_rate_bands
import importlib

ro = importlib.import_module('heliolinc3d_gpu.rolling')
from heliolinc3d_gpu.cli import main


def _key(df):
    return sorted(tuple(sorted(map(int, o))) for o in df.obsIds)


def test_band_edges_and_overlap():
    rates = np.r_[np.full(50, 0.1), np.full(50, 1.0), np.full(50, 2.0)]
    e = rate_band_edges(rates, 3, rate_range=(0.001, 3.0))
    assert e[0] == 0.001 and e[-1] == 3.0 and len(e) == 4
    assert rate_band_edges(rates, 1, rate_range=(0.001, 3.0)).tolist() == [0.001, 3.0]
    pairs = np.arange(8).reshape(4, 2)
    b = split_rate_bands(pairs, np.array([0.2, 0.39, 0.45, 0.9]), np.array([0.1, 0.4, 1.0]), overlap=0.25)
    assert [len(p) for p, _ in b] == [3, 3]                  # 0.39 and 0.45 lie in both bands
    assert b[0][1][0] == 0.1 and b[1][1][1] == 1.0


def test_rolling_rate_bands_same_linkages():
    det = make_synthetic(n_mba=40, n_neo=4, false_per_visit=50, seed=5)
    hyps = hypothesis_grid(1.0, 3.6, 6, 0.01, 3)
    ref = ro.rolling(det, 8, 4, hyps, backend=Backend(False), tracklet_workers=1)
    res = ro.rolling(det, 8, 4, hyps, backend=Backend(False), tracklet_workers=1, rate_bands=3)
    assert len(ref) > 20 and _key(res) == _key(ref)
    # a narrow overlap may add a fragment of an object that crosses a band edge, but loses nothing
    res = ro.rolling(det, 8, 4, hyps, backend=Backend(False), tracklet_workers=1, rate_bands=3, rate_overlap=0.25)
    assert set(_key(ref)) <= set(_key(res))


def test_parse_gpus():
    assert parse_gpus(None) is None and parse_gpus('') is None
    assert parse_gpus('0,2, 3') == [0, 2, 3]


def test_gpu_worker_takes_its_device(monkeypatch, tmp_path):
    """The per-GPU pool worker takes one id from the queue, makes it current and links its window."""
    import heliolinc3d_gpu.backend as be
    used = []
    monkeypatch.setattr(be, 'use_device', lambda d: used.append(d))
    det = make_synthetic(n_mba=20, n_neo=0, false_per_visit=10, seed=2)
    q = mp.get_context('spawn').Queue()
    q.put(3)
    det = det.sort_values('night', kind='stable').reset_index(drop=True)
    store = ro.build_tracklets(det, {}, workers=1, rate_bands=2, directory=str(tmp_path / 'shared'))
    shared = ro.share_arrays(det, (), store.directory)
    ro._init(shared, q, False)
    assert used == [3]
    assert isinstance(ro._PAIRS.bands[0], np.memmap) and isinstance(ro._COLS['RA'], np.memmap)
    job = (int(det.night.min()) + 1, 8, hypothesis_grid(1.8, 3.6, 4, 0.006, 3), 30, None, {})
    r = ro._run_window(job)
    ref = ro.link_window(det, *job[:3], Backend(False), 30, None, tracklets=store)
    assert len(r) > 5 and _key(r) == _key(ref)


def test_cli_link_bands_with_worker_pool(tmp_path):
    det = make_synthetic(n_mba=30, n_neo=0, false_per_visit=20, seed=4)
    p = tmp_path / 'd.csv'
    det.to_csv(p, index=False)
    out1, out2 = tmp_path / 'a.parquet', tmp_path / 'b.parquet'
    base = ['link', str(p), '--device', 'cpu', '--n-r', '5', '--n-rdot', '3', '--progress', 'off', '--min-motion', '0']
    main(base + ['-o', str(out1)])
    main(base + ['-o', str(out2), '--rate-bands', '2', '--workers', '2', '--tracklet-workers', '1'])
    import pandas as pd
    a, b = pd.read_parquet(out1), pd.read_parquet(out2)
    assert len(a) > 10 and _key(a) == _key(b)
