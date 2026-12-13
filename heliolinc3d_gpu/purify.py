"""Steps around the linker that raise purity and keep dense data tractable.

- `exclusive`: give every detection to at most one linkage (greedy, best linkage first).
- `thin_exposures`: thin long sequences of repeat exposures of one field (deep-drilling cadence) before linking.
- `reattach`: after linking, add back thinned detections that lie on a linkage's orbit, and refit.

The defaults were tuned on noiseless data (Rubin PPDB detections that are all known asteroids). With
artefacts in the input, check them again.
"""
import numpy as np
import pandas as pd
import scipy.spatial as sc
from . import geometry as ge
from . import chi2 as chi2mod


def exclusive(df, chi2_max=None):
    """Greedy de-duplication: no detection appears in two linkages.

    Linkages are taken best first (most detections, then lowest `chi2_red`); a linkage that shares any
    detection with one already kept is dropped. On noiseless Rubin PPDB data this removed 11 of 12 mixed
    linkages at no loss of completeness.

    Args:
        df: linker output with `obsIds`, `n_obs`, `chi2_red`.
        chi2_max: consider only linkages below this chi2_red (None: all).

    Returns:
        the kept rows, sorted by `chi2_red`.
    """
    if not len(df):
        return df
    d = df if chi2_max is None else df[df.chi2_red < chi2_max]
    order = np.lexsort((d.chi2_red.values, -d.n_obs.values))
    used, keep = set(), []
    ids = d.obsIds.values
    for k in order:
        s = ids[k]
        if used.isdisjoint(s):
            keep.append(k)
            used.update(s)
    return d.iloc[keep].sort_values('chi2_red').reset_index(drop=True)


def thin_exposures(det, gap_min=30.0, max_repeats=3, overlap=0.5, rate_deg=0.5, tol_arcsec=2.0):
    """Mask of detections to link: thin long sequences of repeat exposures of one field.

    Exposures are detections sharing station and time (to 0.1 s), taken in time order per station and night.
    Two exposures show the same field when at least a fraction `overlap` of the later one's detections have a
    counterpart in the earlier one within `rate_deg` x dt + `tol_arcsec`. An exposure is dropped when
    `max_repeats` kept exposures of its field were taken in the preceding `gap_min` minutes. Survey cadence
    (2-3 visits of a field per night) is untouched: on Rubin PPDB survey nights 1 % of detections were dropped
    and 6 of 1,640 findable objects lost that status. Deep-drilling sequences (an exposure every 30-40 s) keep
    `max_repeats` exposures per `gap_min`; without this they make millions of tracklets between neighbouring
    objects. `reattach` adds the dropped detections back after linking.

    Args:
        det: detections (`time`, `RA`, `DEC`, `night`, optional `station`).
        gap_min: window for counting repeats [min] (None or 0: keep all).
        max_repeats: kept exposures of one field per window.
        overlap: fraction of shared detections that makes two exposures the same field.
        rate_deg: motion allowed between the two exposures [deg/day].
        tol_arcsec: astrometric tolerance [arcsec].

    Returns:
        boolean array, True for detections to link.
    """
    n = len(det)
    if not gap_min:
        return np.ones(n, bool)
    st = det.station.values.astype(np.int64) if 'station' in det else np.zeros(n, np.int64)
    t = det.time.values.astype(float)
    ts = np.round(t*864000).astype(np.int64)
    u = ge.radec_to_ecliptic_unit(np, det.RA.values, det.DEC.values)
    keep = np.ones(n, bool)
    gap = gap_min/1440
    frame = pd.DataFrame(dict(st=st, night=det.night.values, ts=ts))
    for _, g in frame.groupby(['st', 'night']):
        ex = g.groupby('ts').indices                       # exposure time -> positions within g
        times = sorted(ex)
        if len(times) < 2:
            continue
        rows = g.index.values
        kept = []                                          # (time, row indices, KD-tree)
        for tt in times:
            ri = rows[ex[tt]]
            tday = tt/864000
            redundant, repeats = False, 0
            for kt, kr, tree in reversed(kept):
                dt = tday - kt
                if dt >= gap:
                    break
                R = 2*np.sin(np.radians(rate_deg*dt + tol_arcsec/3600)/2)
                d, _ = tree.query(u[ri], distance_upper_bound=R)
                if np.mean(np.isfinite(d)) >= overlap:
                    repeats += 1
                    if repeats >= max_repeats:
                        redundant = True
                        break
            if redundant:
                keep[ri] = False
            else:
                kept.append((tday, ri, sc.cKDTree(u[ri])))
    return keep


def reattach(df, det, linked_mask, radius_arcsec=1.0, chi2_iters=30, backend=None):
    """Add detections removed by `thin_exposures` back to the linkages whose orbit passes through them.

    For every linkage and every night it covers, the fitted orbit is evaluated at the times of the thinned
    exposures of that night; a thinned detection within `radius_arcsec` of the prediction joins the
    linkage (the nearest one per exposure). Linkages that gained detections are refitted.

    Args:
        df: linker output (states `x`..`vz` at `epoch`).
        det: all detections, in the order used for `linked_mask`.
        linked_mask: True for detections that were linked, False for the thinned ones.
        radius_arcsec: match radius.
        chi2_iters: Levenberg-Marquardt iterations of the refit.
        backend: array backend for the refit (default NumPy).

    Returns:
        df with grown `obsIds`, `n_obs`, refitted states, `chi2`, `dof`, `chi2_red`, and `n_reattached`.
    """
    df = df.copy()
    df['n_reattached'] = 0
    if not len(df) or linked_mask.all():
        return df
    xp = backend.xp if backend is not None else np
    d = det.reset_index(drop=True)
    st = d.station.values.astype(np.int64) if 'station' in d else np.zeros(len(d), np.int64)
    u_all = ge.radec_to_ecliptic_unit(np, d.RA.values, d.DEC.values)
    o_all = d[['x_obs', 'y_obs', 'z_obs']].values.astype(float)
    t_all = d.time.values.astype(float)
    sig_all = np.radians((d.sigma_arcsec.values if 'sigma_arcsec' in d else np.full(len(d), 0.1))/3600)
    row_of = pd.Series(np.arange(len(d)), index=d.obsId.values)
    thin = np.flatnonzero(~linked_mask)
    tn = pd.DataFrame(dict(i=thin, night=d.night.values[thin], st=st[thin], ts=np.round(t_all[thin]*864000).astype(np.int64)))
    by_night = {n: g for n, g in tn.groupby('night')}
    R = np.radians(radius_arcsec/3600)
    grown = {}
    for k, row in enumerate(df.itertuples(index=False)):
        rows = row_of.reindex(row.obsIds).values
        add = []
        S = np.array([[row.x, row.y, row.z, row.vx, row.vy, row.vz]])
        for n in np.unique(d.night.values[rows]):
            g = by_night.get(n)
            if g is None:
                continue
            ex = g.drop_duplicates(['st', 'ts'])
            up = chi2mod._predict(np, S, np.zeros(len(ex), np.int64), t_all[ex.i.values], o_all[ex.i.values], row.epoch)
            pred = dict(zip(zip(ex.st.values, ex.ts.values), up))
            gi = g.i.values
            P = np.array([pred[(s, t)] for s, t in zip(g.st.values, g.ts.values)])
            dist = np.linalg.norm(u_all[gi] - P, axis=1)
            ok = dist < R
            if ok.any():
                cand = pd.DataFrame(dict(i=gi[ok], e=list(zip(g.st.values[ok], g.ts.values[ok])), dist=dist[ok]))
                add.extend(cand.sort_values('dist').drop_duplicates('e').i.tolist())
        if add:
            grown[k] = np.concatenate([rows, np.array(add, np.int64)])
    if not grown:
        return df
    ks = np.array(list(grown))
    ci = np.concatenate([np.full(len(grown[k]), j) for j, k in enumerate(ks)])
    mem = np.concatenate([grown[k] for k in ks])
    S0 = df.loc[ks, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values.astype(float)
    # each linkage keeps its own epoch (rolling windows and union arcs differ); refine takes one, so shift times
    ep = df.epoch.values[ks].astype(float)
    tt = t_all[mem] - ep[ci]
    S, chi, dof = chi2mod.refine(xp, xp.asarray(S0), xp.asarray(ci), xp.asarray(u_all[mem]), xp.asarray(tt),
                                 xp.asarray(o_all[mem]), xp.asarray(sig_all[mem]), 0.0, iters=chi2_iters)
    if xp is not np:
        S, chi, dof = (a.get() for a in (S, chi, dof))
    ids = d.obsId.values
    obs = df.obsIds.tolist()
    for j, k in enumerate(ks):
        obs[k] = ids[grown[k]]
    df['obsIds'] = obs
    df.loc[ks, 'n_reattached'] = [len(grown[k]) - df.n_obs.iloc[k] for k in ks]
    df.loc[ks, 'n_obs'] = [len(grown[k]) for k in ks]
    df.loc[ks, ['x', 'y', 'z', 'vx', 'vy', 'vz']] = S
    df.loc[ks, 'chi2'] = chi
    df.loc[ks, 'dof'] = dof
    df['chi2_red'] = df.chi2/np.maximum(df.dof, 1)
    return df.sort_values('chi2_red').reset_index(drop=True)
