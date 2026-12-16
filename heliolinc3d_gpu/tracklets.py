"""One-time, hypothesis-independent tracklet (pair) building on the CPU.

Detections are grouped into exposures (same station, same time to 0.1 s). Pairs are searched only between two
exposures of one night that are between `dtmin` and `dtmax` apart and whose footprints can hold a pair, with the
search radius set by the largest allowed rate times that exposure pair's time difference. Neighbours within the
same exposure, which dominate a plain radius search in dense fields, are never visited. Nights are independent
and run in parallel with `workers` processes. `night_tracklets` builds the pairs of a whole data set once, and
`window_tracklets` cuts out the pairs of one rolling window, so a night is paired only once however many
windows contain it.
"""
import os

import numpy as np
import scipy.spatial as sc

#: exposure grouping tolerance [day] (0.1 s, as for the linker's exposure ids)
_EXPO_DT = 0.1/86400


def _chord(angle_rad):
    return 2*np.sin(np.minimum(angle_rad, np.pi)/2)


def _filter(p, u, t, station, obs, dtmin, dtmax, ratemax_deg, ratemin_deg, cross_station, rho_floor):
    """The exact pair criteria (order t_i < t_j is imposed here)."""
    if len(p) == 0:
        return np.zeros((0, 2), np.int64)
    sw = t[p[:, 1]] < t[p[:, 0]]
    p[sw] = p[sw][:, ::-1]
    dt = t[p[:, 1]] - t[p[:, 0]]
    same = station[p[:, 0]] == station[p[:, 1]]
    ang = 2*np.arcsin(np.clip(np.linalg.norm(u[p[:, 1]] - u[p[:, 0]], axis=1)/2, 0, 1))
    rate = np.degrees(ang)/np.maximum(dt, 1e-12)
    ok = same & (dt >= dtmin) & (dt <= dtmax) & (rate <= ratemax_deg) & (rate >= ratemin_deg)
    if cross_station:
        par = np.linalg.norm(obs[p[:, 1]] - obs[p[:, 0]], axis=1)/rho_floor
        ok |= (~same) & (dt >= dtmin) & (dt <= dtmax) & (np.degrees(np.maximum(ang - par, 0))/np.maximum(dt, 1e-12) <= ratemax_deg)
    return p[ok]


def _night_pairs_kdtree(u, t, station, obs, dtmin, dtmax, ratemax_deg, ratemin_deg, cross_station, max_baseline,
                        rho_floor):
    """Pairs of one night (local indices) from a single radius search (the 0.2.22 method); used for
    cross-station pairing."""
    R = _chord(np.radians(ratemax_deg)*dtmax)
    if cross_station:
        R = R + max_baseline/rho_floor
    p = sc.cKDTree(u).query_pairs(min(R, 2.0), output_type='ndarray')
    return _filter(p.astype(np.int64), u, t, station, obs, dtmin, dtmax, ratemax_deg, ratemin_deg, cross_station,
                   rho_floor)


def _night_pairs_exposures(u, t, station, obs, dtmin, dtmax, ratemax_deg, ratemin_deg, rho_floor):
    """Pairs of one night and station (local indices), searched exposure pair by exposure pair."""
    key = np.round(t/_EXPO_DT).astype(np.int64)
    order = np.argsort(key, kind='stable')
    ek, start = np.unique(key[order], return_index=True)
    members = np.split(order, start[1:])
    tmin = np.array([t[m].min() for m in members])
    tmax = np.array([t[m].max() for m in members])
    cen = np.array([u[m].mean(axis=0) for m in members])
    cen /= np.maximum(np.linalg.norm(cen, axis=1), 1e-300)[:, None]
    rad = np.array([np.linalg.norm(u[m] - cen[k], axis=1).max() for k, m in enumerate(members)])
    trees = {}

    def tree(k):
        if k not in trees:
            trees[k] = sc.cKDTree(u[members[k]])
        return trees[k]

    out = []
    n = len(members)                                  # exposures are in time order (key = rounded time)
    for a in range(n):
        for b in range(a + 1, n):
            if tmin[b] - tmax[a] > dtmax:
                break
            if tmax[b] - tmin[a] < dtmin:
                continue
            R = _chord(np.radians(ratemax_deg)*(tmax[b] - tmin[a]))*(1 + 1e-9) + 1e-15
            if np.linalg.norm(cen[a] - cen[b]) > rad[a] + rad[b] + R:
                continue
            m = tree(a).sparse_distance_matrix(tree(b), R, output_type='ndarray')
            if len(m):
                out.append(np.stack([members[a][m['i']], members[b][m['j']]], 1))
    p = np.vstack(out).astype(np.int64) if out else np.zeros((0, 2), np.int64)
    return _filter(p, u, t, station, obs, dtmin, dtmax, ratemax_deg, ratemin_deg, False, rho_floor)


def _night_job(args):
    idx, u, t, station, obs, kw = args
    kw = dict(kw)
    cross = kw.pop('cross_station')
    max_baseline = kw.pop('max_baseline')
    if cross:
        p = _night_pairs_kdtree(u, t, station, obs, cross_station=True, max_baseline=max_baseline, **kw)
    else:
        p = _night_pairs_exposures(u, t, station, obs, **kw)
    return idx[p] if len(p) else np.zeros((0, 2), np.int64)


def make_tracklets(u, t, night, station, obs, dtmin=5/1440, dtmax=2/24, ratemax_deg=3.0, ratemin_deg=1e-3,
                   cross_station=False, max_baseline=0.0, rho_floor=0.05, workers=1, callback=None):
    """Pairs (i, j), t_i < t_j, of detections in the same night.

    u: (n,3) unit line-of-sight vectors (ecliptic), t: times [MJD TDB], night: int, station: int id,
    obs: (n,3) heliocentric observer positions.
    Same-station pairs: dtmin <= dt <= dtmax [day] and angular rate between ratemin and ratemax [deg/day].
    cross_station=True also pairs detections from different stations in the same night; the angular
    search is widened by the parallax max_baseline/rho_floor [rad].
    workers: processes over nights (1: in this process; 0 or None: all CPUs).
    callback(done, total): called after every night.
    Returns an (m, 2) int64 array sorted by (i, j).
    """
    u = np.ascontiguousarray(u, float); t = np.ascontiguousarray(t, float)
    night = np.asarray(night).astype(np.int64); station = np.asarray(station).astype(np.int64)
    obs = np.ascontiguousarray(obs, float)
    keys = night if cross_station else night*100000 + station
    order = np.argsort(keys, kind='stable')
    if len(order):
        _, start = np.unique(keys[order], return_index=True)
        groups = [g for g in np.split(order, start[1:]) if len(g) >= 2]
    else:
        groups = []
    kw = dict(dtmin=dtmin, dtmax=dtmax, ratemax_deg=ratemax_deg, ratemin_deg=ratemin_deg,
              cross_station=cross_station, max_baseline=max_baseline, rho_floor=rho_floor)
    jobs = ((g, u[g], t[g], station[g], obs[g], kw) for g in groups)
    if not workers or workers < 0:
        workers = os.cpu_count() or 1
    out = []
    if workers > 1 and len(groups) > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(min(workers, len(groups))) as pool:
            for k, p in enumerate(pool.imap_unordered(_night_job, jobs)):
                out.append(p)
                if callback is not None:
                    callback(k + 1, len(groups))
    else:
        for k, job in enumerate(jobs):
            out.append(_night_job(job))
            if callback is not None:
                callback(k + 1, len(groups))
    out = [p for p in out if len(p)]
    if not out:
        return np.zeros((0, 2), np.int64)
    p = np.vstack(out)
    return p[np.lexsort((p[:, 1], p[:, 0]))]


def night_tracklets(detections, tracklet_kw=None, cross_station=False, max_baseline=0.0, workers=1,
                    callback=None):
    """Tracklets of a whole detection table (positional indices), built once for every rolling window."""
    from . import geometry as ge
    d = detections
    u = ge.radec_to_ecliptic_unit(np, d.RA.values, d.DEC.values)
    st = d.station.values if 'station' in d else np.zeros(len(d), np.int64)
    return make_tracklets(u, d.time.values.astype(float), d.night.values, st,
                          d[['x_obs', 'y_obs', 'z_obs']].values.astype(float), cross_station=cross_station,
                          max_baseline=max_baseline, workers=workers, callback=callback, **(tracklet_kw or {}))


def window_tracklets(pairs, rows):
    """Pairs with both detections among `rows` (sorted positional indices), re-indexed to positions in `rows`."""
    rows = np.asarray(rows)
    if not len(pairs) or not len(rows):
        return np.zeros((0, 2), np.int64)
    pos = np.minimum(np.searchsorted(rows, pairs), len(rows) - 1)
    ok = (rows[pos] == pairs).all(axis=1)
    return pos[ok].astype(np.int64)


def pair_rates(u, t, pairs):
    """Angular rate [deg/day] of every tracklet."""
    if not len(pairs):
        return np.zeros(0)
    i, j = pairs[:, 0], pairs[:, 1]
    ang = 2*np.arcsin(np.clip(np.linalg.norm(u[j] - u[i], axis=1)/2, 0, 1))
    return np.degrees(ang)/np.maximum(t[j] - t[i], 1e-12)


def rate_band_edges(rates, n_bands=1, edges=None, rate_range=None):
    """Band edges [deg/day]: the given `edges`, or `n_bands` bands with equal numbers of tracklets (quantiles of
    `rates`), spanning `rate_range` (default: the range of `rates`)."""
    if edges is not None:
        e = np.unique(np.asarray(edges, float))
        if len(e) < 2:
            raise ValueError('rate edges need at least two values')
        return e
    lo, hi = rate_range if rate_range is not None else ((rates.min(), rates.max()) if len(rates) else (0.0, 1.0))
    if n_bands <= 1 or not len(rates):
        return np.array([lo, hi], float)
    q = np.quantile(rates, np.linspace(0, 1, n_bands + 1)[1:-1])
    return np.unique(np.r_[lo, q, hi])


def split_rate_bands(pairs, rates, edges, overlap=0.5):
    """Tracklets of every rate band. Band k holds the rates in [edges[k]/(1+overlap), edges[k+1]*(1+overlap)],
    so an object whose tracklet rates vary by less than the overlap factor has all its tracklets in one band.
    Returns a list of (pairs, (lo, hi)), one per band; a tracklet in an overlap is in both bands."""
    out = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k]/(1 + overlap), edges[k + 1]*(1 + overlap)
        if k == 0:
            lo = edges[0]
        if k == len(edges) - 2:
            hi = edges[-1]
        m = (rates >= lo) & (rates <= hi)
        out.append((pairs[m], (float(lo), float(hi))))
    return out
