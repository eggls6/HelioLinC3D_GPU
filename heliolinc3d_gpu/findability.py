"""Findability and linkage scoring in the style of difi ("Did I Find It?", Moeyens et al.).

Two steps, as in [difi](https://github.com/moeyensj/difi):

1. **Findability** (difi's CIFI, "Can I Find It?"): which known objects have an observation pattern that a linker
   should be able to find. Needs only the detections and their truth column `obj`.
2. **Linkage scoring** (difi's DIFI): classify each linkage as pure, contaminated or mixed, decide which objects were
   found, and compute completeness = found findable objects / findable objects.

This is an independent NumPy/pandas implementation of difi's definitions, so it needs no Rust toolchain. The
defaults follow difi: tracklets of at least 2 detections separated by at most 1.5 h and by at least 1 arcsec,
on at least 3 nights; linkages need at least 6 detections, and at most 20 % contamination.

Detections whose `obj` is missing, empty, `nan` or `FD` are false or unknown detections. They are never findable,
and in a linkage they count as contamination.
"""
import numpy as np
import pandas as pd

UNKNOWN = ('', 'nan', 'None', 'NaN', '<NA>', 'FD')


def _labels(obj):
    s = pd.Series(obj).astype(str).str.strip()
    return s.where(~s.isin(UNKNOWN), None)


def _windows(nights, window_nights):
    """Night ranges [start, end] to test: the whole span, or sliding windows of `window_nights` nights."""
    lo, hi = int(nights.min()), int(nights.max())
    if not window_nights or hi - lo + 1 <= window_nights:
        return [(lo, hi)]
    return [(s, s + window_nights - 1) for s in range(lo, hi - window_nights + 2)]


def _tracklet_nights(t, ra, dec, night, tracklet_min_obs, max_obs_separation, min_angular_sep):
    """Nights on which one object's detections form a tracklet (difi's tracklet metric)."""
    good = []
    for n in np.unique(night):
        m = night == n
        tt, order = t[m], np.argsort(t[m])
        tt, r, d = tt[order], np.radians(ra[m][order]), np.radians(dec[m][order])
        if tracklet_min_obs > 1:
            close = np.zeros(len(tt), bool)
            gap = np.diff(tt) <= max_obs_separation
            close[:-1] |= gap
            close[1:] |= gap
            if close.sum() < tracklet_min_obs:
                continue
            r, d = r[close], d[close]
            if min_angular_sep > 0:
                cosd = (np.sin(d)[:, None]*np.sin(d)[None, :]
                        + np.cos(d)[:, None]*np.cos(d)[None, :]*np.cos(r[:, None] - r[None, :]))
                sep = np.degrees(np.arccos(np.clip(cosd, -1, 1)))*3600
                if (sep >= min_angular_sep).any(axis=1).sum() < tracklet_min_obs:
                    continue
        good.append(int(n))
    return np.array(good, dtype=np.int64)


def _sarc_discovery(t, night, a_au=None):
    """First night on which an object's detections satisfy the Rubin SARC pattern (no orbit fit), or -1.

    Rule A: >= 4 nights with >= 2 detections over >= 3 days; or exactly 3 such nights over 3-15 days plus >= 2
    other nights within 10 days of them. Rule B (only if `a_au` >= 30): >= 8 detections on >= 6 nights within
    30 days, one night with >= 2 detections.
    """
    order = np.argsort(t)
    t, night = t[order], night[order]
    un = np.unique(night)
    for n_end in un:                                   # grow the arc night by night
        m = night <= n_end
        tt, nn = t[m], night[m]
        u, c = np.unique(nn, return_counts=True)
        tn = u[c >= 2]
        if len(tn) >= 3:
            ttn = tt[np.isin(nn, tn)]
            arc = ttn.max() - ttn.min()
            if len(tn) >= 4 and arc >= 3:
                return int(n_end)
            if len(tn) == 3 and 3 <= arc <= 15:
                single = tt[~np.isin(nn, tn)]
                sn = nn[~np.isin(nn, tn)]
                near = (single >= ttn.min() - 10) & (single <= ttn.max() + 10)
                if len(np.unique(sn[near])) >= 2:
                    return int(n_end)
        if a_au is not None and a_au >= 30:
            for start in u:
                w = (tt >= tt[nn == start].min()) & (tt <= tt[nn == start].min() + 30)
                uw, cw = np.unique(nn[w], return_counts=True)
                if w.sum() >= 8 and len(uw) >= 6 and (cw >= 2).any():
                    return int(n_end)
    return -1


def findable_objects(detections, metric='tracklets', min_nights=3, tracklet_min_obs=2,
                     max_obs_separation=1.5/24, min_angular_sep=1.0, min_obs=6, min_nightly_obs=1,
                     window_nights=None):
    """Decide which objects are findable from their detections.

    Args:
        detections: DataFrame with `obj`, `time`, `RA`, `DEC`, `night` (the linker input plus a truth column).
        metric: 'tracklets' (difi's tracklet metric), 'singletons' (difi's singleton metric), or 'sarc' (the
            detection pattern of Rubin's SARC submission criteria, see `heliolinc3d_gpu.sarc`; for rule B the
            detections need a column `a_au` with the object's semimajor axis, otherwise only rule A is used).
        min_nights: nights needed: nights with a tracklet ('tracklets'), or nights with detections ('singletons').
        tracklet_min_obs: detections per tracklet.
        max_obs_separation: largest time between consecutive tracklet detections [day].
        min_angular_sep: a tracklet must move at least this much [arcsec]; 0 disables the check.
        min_obs: detections needed in total ('singletons').
        min_nightly_obs: detections needed on each night when exactly `min_nights` nights are used ('singletons').
        window_nights: if set, the pattern must fit in some window of this many consecutive nights (difi's
            sliding partitions; use the linking window). If unset, all detections count together.

    Returns:
        DataFrame, one row per known object: `obj`, `n_obs`, `n_nights`, `n_good_nights` (tracklet nights, or
        nights with detections), `findable`, and `discovery_night` (the night on which the pattern is first
        complete; -1 if not findable).
    """
    lab = _labels(detections['obj'])
    d = detections.assign(_obj=lab.values)[lab.notna().values]
    rows = []
    for o, g in d.groupby('_obj', sort=True):
        night = g.night.values.astype(np.int64)
        disc = -1
        if metric == 'sarc':
            a_au = float(g.a_au.iloc[0]) if 'a_au' in g else None
            for lo, hi in _windows(night, window_nights):
                w = (night >= lo) & (night <= hi)
                first = _sarc_discovery(g.time.values[w], night[w], a_au)
                if first >= 0:
                    disc = first if disc < 0 else min(disc, first)
            un, cn = np.unique(night, return_counts=True)
            rows.append({'obj': o, 'n_obs': len(g), 'n_nights': len(un), 'n_good_nights': int((cn >= 2).sum()),
                         'findable': disc >= 0, 'discovery_night': disc})
            continue
        if metric == 'tracklets':
            goodn = _tracklet_nights(g.time.values, g.RA.values, g.DEC.values, night, tracklet_min_obs,
                                     max_obs_separation, min_angular_sep)
        elif metric == 'singletons':
            goodn = np.unique(night)
        else:
            raise ValueError(f'unknown metric {metric!r}')
        for lo, hi in _windows(night, window_nights):
            w = goodn[(goodn >= lo) & (goodn <= hi)]
            if len(w) < min_nights:
                continue
            if metric == 'singletons':
                inw = night[(night >= lo) & (night <= hi)]
                cnt = pd.Series(inw).value_counts().sort_index()
                ok, cum = -1, 0
                for k, (n, c) in enumerate(cnt.items()):
                    cum += c
                    if k + 1 >= min_nights and cum >= min_obs and \
                            (k + 1 > min_nights or (cnt.iloc[:k + 1] >= min_nightly_obs).all()):
                        ok = int(n)
                        break
                if ok < 0:
                    continue
                first = ok
            else:
                first = int(w[min_nights - 1])
            disc = first if disc < 0 else min(disc, first)
        rows.append({'obj': o, 'n_obs': len(g), 'n_nights': len(np.unique(night)), 'n_good_nights': len(goodn),
                     'findable': disc >= 0, 'discovery_night': disc})
    return pd.DataFrame(rows, columns=['obj', 'n_obs', 'n_nights', 'n_good_nights', 'findable', 'discovery_night'])


def classify_linkages(detections, result, contamination_percentage=20.0, min_obs=6):
    """Classify linkages as difi does.

    A linkage is **pure** if all its detections belong to one known object, **contaminated** if the most common
    known object holds at least (100 - `contamination_percentage`) % of them, and **mixed** otherwise. A pure or
    contaminated linkage *finds* its object if that object has at least `min_obs` detections in it.

    Args:
        detections: DataFrame with `obsId` and truth column `obj`.
        result: linker output with `obsIds` (one array of obsIds per linkage); other columns are kept.

    Returns:
        `result` with added columns `linked_obj`, `n_linked`, `contamination` [%], `pure`, `contaminated`,
        `mixed`, `found`.
    """
    lab = pd.Series(_labels(detections['obj']).values, index=detections.obsId.values)
    out = result.copy()
    linked, nlinked, cont, pure, contam, mixed, found = [], [], [], [], [], [], []
    for ids in result.obsIds:
        o = lab.reindex(list(ids)).values
        n = len(o)
        known = pd.Series(o[pd.notna(o)])
        if len(known):
            vc = known.value_counts()
            top, ntop = vc.index[0], int(vc.iloc[0])
        else:
            top, ntop = None, 0
        c = 100.0*(1 - ntop/n) if n else 100.0
        p = ntop == n and n > 0
        ct = not p and top is not None and c <= contamination_percentage
        linked.append(top if (p or ct) else None)
        nlinked.append(ntop)
        cont.append(c)
        pure.append(p)
        contam.append(ct)
        mixed.append(not p and not ct)
        found.append((p or ct) and ntop >= min_obs)
    out['linked_obj'], out['n_linked'], out['contamination'] = linked, nlinked, cont
    out['pure'], out['contaminated'], out['mixed'], out['found'] = pure, contam, mixed, found
    return out


def summarize(findable, linkages=None, chi2_cuts=(np.inf,)):
    """One-row-per-cut summary: findable objects, found findable objects, completeness and linkage purity.

    Args:
        findable: output of `findable_objects`.
        linkages: output of `classify_linkages`, or None for findability only.
        chi2_cuts: reduced-chi^2 limits applied to the linkages (needs a `chi2_red` column).
    """
    fset = set(findable.obj[findable.findable])
    base = {'objects': len(findable), 'findable': len(fset)}
    if linkages is None:
        return pd.DataFrame([base])
    rows = []
    for c in chi2_cuts:
        L = linkages if 'chi2_red' not in linkages or not np.isfinite(c) else linkages[linkages.chi2_red < c]
        found = set(L.linked_obj[L.found]) & fset
        rows.append({'chi2_red <': c, **base, 'found': len(found),
                     'completeness %': round(100.0*len(found)/len(fset), 1) if fset else np.nan,
                     'linkages': len(L), 'pure': int(L.pure.sum()), 'contaminated': int(L.contaminated.sum()),
                     'mixed': int(L.mixed.sum()),
                     'found not findable': len(set(L.linked_obj[L.found]) - fset)})
    return pd.DataFrame(rows)


def per_object(findable, linkages):
    """Add to the findability table how many pure / contaminated linkages found each object."""
    f = findable.copy()
    g = linkages[linkages.found].groupby('linked_obj')
    f['found_pure'] = f.obj.map(g.pure.sum()).fillna(0).astype(int)
    f['found_contaminated'] = f.obj.map(g.contaminated.sum()).fillna(0).astype(int)
    f['found'] = (f.found_pure + f.found_contaminated) > 0
    return f
