"""One-time, hypothesis-independent tracklet (pair) building. Runs once per linking window on the CPU
(KD-tree); it is not in the per-hypothesis loop."""
import numpy as np
import scipy.spatial as sc


def make_tracklets(u, t, night, station, obs, dtmin=5/1440, dtmax=2/24, ratemax_deg=3.0, ratemin_deg=1e-3,
                   cross_station=False, max_baseline=0.0, rho_floor=0.05):
    """Pairs (i, j), t_i < t_j, of detections in the same night.
    u: (n,3) unit line-of-sight vectors (ecliptic), t: times [MJD TDB], night: int, station: int id,
    obs: (n,3) heliocentric observer positions.
    Same-station pairs: angular rate between ratemin and ratemax.
    cross_station=True also pairs detections from different stations in the same night; the angular
    search is widened by the parallax max_baseline/rho_floor [rad]."""
    out = []
    keys = night if cross_station else night.astype(np.int64)*100000 + station
    R = 2*np.sin(np.radians(ratemax_deg)*dtmax/2)
    if cross_station:
        R = R + max_baseline/rho_floor
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        if len(idx) < 2:
            continue
        p = sc.cKDTree(u[idx]).query_pairs(min(R, 2.0), output_type='ndarray')
        if len(p) == 0:
            continue
        p = idx[p]
        sw = t[p[:, 1]] < t[p[:, 0]]
        p[sw] = p[sw][:, ::-1]
        dt = t[p[:, 1]] - t[p[:, 0]]
        same = station[p[:, 0]] == station[p[:, 1]]
        ang = 2*np.arcsin(np.clip(np.linalg.norm(u[p[:, 1]] - u[p[:, 0]], axis=1)/2, 0, 1))
        rate = np.degrees(ang)/np.maximum(dt, 1e-12)
        ok_same = same & (dt >= dtmin) & (dt <= dtmax) & (rate <= ratemax_deg) & (rate >= ratemin_deg)
        if cross_station:
            par = np.linalg.norm(obs[p[:, 1]] - obs[p[:, 0]], axis=1)/rho_floor
            ok_x = (~same) & (dt >= dtmin) & (dt <= dtmax) & (np.degrees(np.maximum(ang - par, 0))/np.maximum(dt, 1e-12) <= ratemax_deg)
            ok = ok_same | ok_x
        else:
            ok = ok_same
        out.append(p[ok])
    return np.vstack(out) if out else np.zeros((0, 2), dtype=np.int64)
