import os
import numpy as np
import pandas as pd

from heliolinc3d_gpu.tracklets import make_tracklets, window_tracklets, _night_pairs_kdtree
from heliolinc3d_gpu.ppdb import static_sources, convert


def _dense(seed=1, nights=2, expos=12, n=300):
    rng = np.random.default_rng(seed)
    U, T, N = [], [], []
    for night in range(nights):
        for e in range(expos):
            t = 60000 + night + 0.05 + e*0.006
            ra = np.radians(10 + (e % 3)*0.4) + rng.normal(0, 0.004, n)
            dec = np.radians(5) + rng.normal(0, 0.004, n)
            U.append(np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)], 1))
            T.append(t + rng.uniform(0, 5e-7, n))          # per-detector midpoints differ by < 0.1 s
            N.append(np.full(n, night))
    u = np.vstack(U); t = np.concatenate(T); night = np.concatenate(N)
    return u, t, night, np.zeros(len(t), np.int64), np.zeros((len(t), 3))


def _brute(u, t, night, station, obs, **kw):
    out = []
    for k in np.unique(night):
        idx = np.flatnonzero(night == k)
        p = _night_pairs_kdtree(u[idx], t[idx], station[idx], obs[idx], dtmin=5/1440, dtmax=2/24, ratemax_deg=3.0,
                                ratemin_deg=1e-3, cross_station=False, max_baseline=0.0, rho_floor=0.05)
        out.append(idx[p])
    return {tuple(x) for x in np.vstack(out)}


def test_exposure_pairing_matches_radius_search():
    u, t, night, st, o = _dense()
    p = make_tracklets(u, t, night, st, o)
    assert len(p) > 1000
    assert {tuple(x) for x in p} == _brute(u, t, night, st, o)
    assert (t[p[:, 1]] > t[p[:, 0]]).all()
    assert (np.lexsort((p[:, 1], p[:, 0])) == np.arange(len(p))).all()


def test_parallel_nights_same_pairs():
    u, t, night, st, o = _dense(nights=3, expos=6, n=150)
    assert (make_tracklets(u, t, night, st, o, workers=2) == make_tracklets(u, t, night, st, o)).all()


def test_window_tracklets_reindexes():
    u, t, night, st, o = _dense(nights=3, expos=6, n=100)
    p = make_tracklets(u, t, night, st, o)
    rows = np.flatnonzero(night >= 1)
    w = window_tracklets(p, rows)
    sub = make_tracklets(u[rows], t[rows], night[rows], st[rows], o[rows])
    assert (w == sub).all()


def test_static_sources_by_id_and_position():
    det = pd.DataFrame({'RA': [10, 10 + 0.5/3600, 20, 30, 30, 40.0], 'DEC': [0.0]*6,
                        'night': [1, 2, 1, 1, 1, 3],
                        'diaObjectId': pd.array([7, 7, 8, pd.NA, pd.NA, 9], dtype='Int64')})
    assert static_sources(det, 2, 'id').tolist() == [True, True, False, False, False, False]
    assert static_sources(det, 2, 'position').tolist() == [True, True, False, False, False, False]
    assert static_sources(det, 3, 'position').sum() == 0


def test_zero_ssobjectid_is_unassociated():
    df = pd.DataFrame({'diaSourceId': [1, 2, 3], 'midpointMjdTai': [61000.1, 61000.2, 61000.3],
                       'ra': [1.0, 2, 3], 'dec': [0.0, 0, 0], 'ssObjectId': [0, 55, 0], 'diaObjectId': [12, 0, 0]})
    out = convert(df)
    assert out.obj.isna().tolist() == [True, False, True]
    assert out.diaObjectId.isna().tolist() == [False, True, True]


def test_store_matches_in_memory_tracklets(tmp_path):
    from heliolinc3d_gpu.tracklets import build_store, night_tracklets
    from heliolinc3d_gpu.synthetic import make_synthetic
    det = make_synthetic(n_mba=30, n_neo=2, false_per_visit=40, seed=1)
    det = det.sort_values('night', kind='stable').reset_index(drop=True)
    ref = {tuple(x) for x in night_tracklets(det)}
    st = build_store(det, str(tmp_path / 's1'), workers=2)
    assert len(st) == 1 and {tuple(x) for x in np.asarray(st.bands[0])} == ref and st.n_unique == len(ref)
    nights = np.unique(det.night)
    w = st.window(nights[1], nights[3])[0]
    rows = np.flatnonzero((det.night >= nights[1]) & (det.night <= nights[3]))
    assert {tuple(x) for x in np.asarray(w)} == {p for p in ref if p[0] in set(rows)}
    sb = build_store(det, str(tmp_path / 's2'), workers=1, rate_bands=3)
    assert len(sb) == 3 and set().union(*({tuple(x) for x in np.asarray(b)} for b in sb.bands)) == ref


def test_parallel_band_split_matches_memory(tmp_path, monkeypatch):
    from heliolinc3d_gpu import tracklets as tr
    from heliolinc3d_gpu.synthetic import make_synthetic
    from heliolinc3d_gpu import geometry as ge
    det = make_synthetic(n_mba=30, n_neo=2, false_per_visit=40, seed=2)
    det = det.sort_values('night', kind='stable').reset_index(drop=True)
    monkeypatch.setattr(tr, '_SPLIT_CHUNK', 97)          # many chunks per night
    a = tr.build_store(det, str(tmp_path / 'a'), workers=3, rate_bands=4)
    b = tr.build_store(det, str(tmp_path / 'b'), workers=1, rate_bands=4)
    pairs = np.asarray(tr.night_tracklets(det))
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    u = ge.radec_to_ecliptic_unit(np, det.RA.values, det.DEC.values)
    r = tr.pair_rates(u, det.time.values.astype(float), pairs)
    nights = det.night.values[pairs[:, 0]]
    for k, (lo, hi) in enumerate(a.band_limits):
        ref = pairs[(r >= lo) & (r <= hi)]
        ref = ref[np.argsort(nights[(r >= lo) & (r <= hi)], kind='stable')]
        assert np.array_equal(np.asarray(a.bands[k]), np.asarray(b.bands[k]))
        assert {tuple(x) for x in ref} == {tuple(x) for x in np.asarray(a.bands[k])}
        for n in np.unique(det.night):                  # window ranges stay correct
            w = np.asarray(a.window(n, n)[k])
            assert set(det.night.values[w[:, 0]]) <= {n}
    assert not any(f.startswith('_') for f in os.listdir(tmp_path / 'a'))


def test_sort_pairs_matches_lexsort():
    from heliolinc3d_gpu.tracklets import _sort_pairs
    rng = np.random.default_rng(3)
    for lo, hi in [(0, 50), (10**6, 10**6 + 5000), (0, 4_000_000_000)]:      # the last one takes the lexsort path
        p = rng.integers(lo, hi, size=(20_000, 2))
        assert np.array_equal(_sort_pairs(p), p[np.lexsort((p[:, 1], p[:, 0]))])
    assert _sort_pairs(np.zeros((0, 2), np.int64)).shape == (0, 2)


def test_store_files_identical_for_any_worker_count(tmp_path):
    from heliolinc3d_gpu.tracklets import build_store
    from heliolinc3d_gpu.synthetic import make_synthetic
    det = make_synthetic(n_mba=40, n_neo=2, false_per_visit=200, seed=4)
    det = det.sort_values('night', kind='stable').reset_index(drop=True)
    a = build_store(det, str(tmp_path / 'a'), workers=1)
    b = build_store(det, str(tmp_path / 'b'), workers=5)
    assert np.array_equal(np.asarray(a.bands[0]), np.asarray(b.bands[0]))
    assert np.array_equal(a.ranges[0], b.ranges[0])
    assert not (tmp_path / 'b' / '_nights').exists()
