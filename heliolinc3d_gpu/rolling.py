"""Rolling linking windows over a long data set: link every window of `window_nights` consecutive nights,
shifted by `step_nights`, and merge the linkages that overlapping windows find more than once."""
import os
import time

import numpy as np
import pandas as pd

from .backend import Backend
from .linker import HelioLinC, hypothesis_grid
from . import geometry as ge
from . import chi2 as chi2mod
from .propagate import propagate
from .progress import Progress
from .tracklets import night_tracklets, window_tracklets, pair_rates, rate_band_edges, split_rate_bands


def window_starts(nights, window_nights=14, step_nights=1):
    """First night label of every window. Windows cover labels [start, start + window_nights - 1].

    The last window always ends on the last night, so every night is covered.
    """
    first, last = int(np.min(nights)), int(np.max(nights))
    if last - first + 1 <= window_nights:
        return [first]
    starts = list(range(first, last - window_nights + 2, step_nights))
    if starts[-1] + window_nights - 1 < last:
        starts.append(last - window_nights + 1)
    return starts


def link_window(detections, start, window_nights, hypotheses, backend=None, chi2_iters=100, chi2_max=None,
                callback=None, tracklets=None, **linker_kw):
    """Link the detections of one window. Returns the ranked linkages with `window_start`, `window_end`.

    `callback(stage, done, total, info)`, if given, is called after every hypothesis (stage 'hypotheses') and
    every fit iteration (stage 'chi2').
    `tracklets`: pairs of positional indices into `detections` built once for all windows (`night_tracklets`);
    the window takes its share of them instead of pairing its nights again. A list of such arrays (rate bands,
    see `build_tracklets`) links every band in turn and merges the candidates of all bands before the fit.
    """
    night = detections.night.values
    rows = np.flatnonzero((night >= start) & (night < start + window_nights))
    sub = detections.iloc[rows]
    if sub.night.nunique() < linker_kw.get('min_nights', 3):
        return pd.DataFrame()
    bands = tracklets if isinstance(tracklets, list) else [tracklets]
    nh = len(hypotheses)*len(bands)
    cands, L = [], None
    for b, pb in enumerate(bands):
        kw = dict(linker_kw) if pb is None else dict(linker_kw, tracklets=window_tracklets(pb, rows))
        L = None                                            # free the previous band's device arrays first
        L = HelioLinC(sub, backend=backend, **kw)
        tag = f'band {b + 1}/{len(bands)}, ' if len(bands) > 1 else ''
        with np.errstate(all='ignore'):
            for k, (r, rd) in enumerate(hypotheses):
                cands.append(L.link_hypothesis(float(r), float(rd)))
                if callback is not None:
                    callback('hypotheses', b*len(hypotheses) + k + 1, nh, f'{tag}{L.ntracklets} tracklets')
    cl = HelioLinC.merge(cands)
    cb = None
    if callback is not None:
        cb = lambda i, n, a: callback('chi2', i, n, f'chi2 fit of {len(cl)} candidates, {a} still improving')
    res = L.finalize(cl, chi2_iters, callback=cb)
    if len(res) and chi2_max is not None:
        res = res[res.chi2_red < chi2_max]
    if len(res):
        res = res.assign(window_start=start, window_end=start + window_nights - 1)
    return res.reset_index(drop=True)


def merge_windows(results, mode='subset', merge_chi2=10.0):
    """Combine the linkages of several windows.

    Args:
        results: list of DataFrames from `link_window`.
        mode: 'none' keeps every row. 'exact' keeps one row per identical detection set (the lowest chi2_red),
            and counts the windows that found it in `n_windows`. 'subset' also drops a linkage whose
            detections are a strict subset of another linkage, when both have chi2_red < merge_chi2.
        merge_chi2: quality threshold for subset removal.

    Returns:
        DataFrame sorted by chi2_red.
    """
    res = [r for r in results if len(r)]
    if not res:
        return pd.DataFrame()
    df = pd.concat(res, ignore_index=True).sort_values('chi2_red', kind='stable').reset_index(drop=True)
    if mode == 'none':
        return df
    key = [tuple(sorted(o.tolist())) for o in df.obsIds]
    df['_key'] = key
    df['n_windows'] = df.groupby('_key')['_key'].transform('size')
    df = df.drop_duplicates('_key', keep='first').reset_index(drop=True)
    if mode == 'subset':
        good = np.flatnonzero(df.chi2_red.values < merge_chi2)
        order = good[np.argsort([-len(df._key.iat[k]) for k in good], kind='stable')]   # largest sets first
        index = {}                                   # obsId -> kept good linkages that contain it
        drop = np.zeros(len(df), bool)
        for k in order:
            ids = df._key.iat[k]
            cand = index.get(ids[0], ())
            if any(len(df._key.iat[j]) > len(ids) and set(ids).issubset(df._key.iat[j]) for j in cand):
                drop[k] = True
                continue
            for o in ids:
                index.setdefault(o, []).append(k)
        df = df[~drop].reset_index(drop=True)
    return df.drop(columns='_key')


def union_refit(detections, df, merge_chi2=10.0, chi2_iters=100, backend=None, progress=None,
                progress_interval=30.0):
    """Join linkages that share detections into one arc per connected group, and keep the joined arc if a
    single two-body fit of all its detections has chi2_red < merge_chi2. Otherwise the members stay as they are.

    Only linkages with chi2_red < merge_chi2 take part. The fit starts from the best member's state,
    propagated to the middle of the joined arc, which becomes the new `epoch`. Joined rows get `n_merged` > 1
    and NaN `var_pos`, `var_vel`.
    """
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components
    if not len(df):
        return df
    B = backend or Backend(False)
    xp = B.xp
    df = df.reset_index(drop=True)
    if 'n_merged' not in df:
        df['n_merged'] = 1
    good = np.flatnonzero(df.chi2_red.values < merge_chi2)
    if good.size < 2:
        return df
    pos = pd.Index(detections.obsId.values)
    rows = [pos.get_indexer(np.asarray(df.obsIds.iat[k])) for k in good]
    ndet = len(detections)
    M = sps.csr_matrix((np.ones(sum(map(len, rows))), (np.repeat(np.arange(good.size), [len(r) for r in rows]),
                        np.concatenate(rows))), shape=(good.size, ndet))
    ncomp, comp = connected_components(M @ M.T, directed=False)
    groups = [np.flatnonzero(comp == c) for c in range(ncomp)]
    groups = [g for g in groups if g.size > 1]
    if not groups:
        return df
    # joined detection sets and starting states
    t_all = detections.time.values.astype(float)
    members, S0, tref, best = [], [], [], []
    chi = df.chi2_red.values
    for g in groups:
        ids = np.unique(np.concatenate([rows[k] for k in g]))
        b = good[g[np.argmin(chi[good[g]])]]
        members.append(ids); best.append(b)
        tref.append(0.5*(t_all[ids].min() + t_all[ids].max()))
        S0.append(df.loc[b, ['x', 'y', 'z', 'vx', 'vy', 'vz', 'epoch']].values.astype(float))
    S0 = np.array(S0); tref = np.array(tref)
    x1, v1 = propagate(np, S0[:, :3], S0[:, 3:6], tref - S0[:, 6])
    S1 = np.concatenate([x1, v1], axis=1)
    # batched fit; chi2.refine takes one epoch, so shift each group's times to a common zero
    ci = np.concatenate([np.full(len(m), k) for k, m in enumerate(members)])
    mem = np.concatenate(members)
    u = ge.radec_to_ecliptic_unit(np, detections.RA.values[mem], detections.DEC.values[mem])
    o = detections[['x_obs', 'y_obs', 'z_obs']].values[mem].astype(float)
    sig_arc = detections.sigma_arcsec.values[mem] if 'sigma_arcsec' in detections else np.full(len(mem), 0.1)
    tt = t_all[mem] - tref[ci]
    with Progress(chi2_iters, f'union refit ({len(groups)} joined arcs)', progress, interval=progress_interval,
                  unit='iterations') as bar:
        S, c2, dof = chi2mod.refine(xp, xp.asarray(S1), xp.asarray(ci), xp.asarray(u), xp.asarray(tt), xp.asarray(o),
                                    xp.asarray(np.radians(sig_arc/3600)), 0.0, iters=chi2_iters,
                                    callback=lambda i, n, a: bar.update(i, f'{a} still improving'))
    S, c2, dof = B.host(S), B.host(c2), B.host(dof)
    red = c2/np.maximum(dof, 1)
    night = detections.night.values
    new, drop = [], set()
    for k, g in enumerate(groups):
        if not (red[k] < merge_chi2):
            continue
        b, rows_g = best[k], good[g]
        drop.update(rows_g.tolist())
        row = df.loc[b].copy()
        row['obsIds'] = detections.obsId.values[members[k]]
        row['n_obs'] = len(members[k]); row['n_nights'] = len(np.unique(night[members[k]]))
        row['var_pos'] = np.nan; row['var_vel'] = np.nan
        row['chi2'] = c2[k]; row['dof'] = dof[k]; row['chi2_red'] = red[k]
        row[['x', 'y', 'z', 'vx', 'vy', 'vz']] = S[k]; row['epoch'] = tref[k]
        if 'window_start' in df:
            row['window_start'] = df.window_start.values[rows_g].min(); row['window_end'] = df.window_end.values[rows_g].max()
        if 'n_windows' in df:
            row['n_windows'] = df.n_windows.values[rows_g].sum()
        row['n_merged'] = len(g)
        new.append(row)
    out = pd.concat([df.drop(index=sorted(drop)), pd.DataFrame(new)], ignore_index=True)
    return out.sort_values('chi2_red', kind='stable').reset_index(drop=True)


def build_tracklets(detections, linker_kw, workers=0, rate_bands=1, rate_edges=None, rate_overlap=0.5,
                    progress=None, progress_interval=30.0, what='reused by every window'):
    """Tracklets of all nights, built once (parallel over nights), split into rate bands.

    Returns a list of pair arrays, one per band (a single entry without bands). Bands: `rate_edges` [deg/day], or
    `rate_bands` bands with equal numbers of tracklets; neighbouring bands overlap by the factor 1 + rate_overlap.
    """
    t0 = time.time()
    nw = workers if workers and workers > 0 else (os.cpu_count() or 1)
    nn = detections.night.nunique()
    with Progress(nn, f'tracklets ({nw} processes)', progress, interval=progress_interval, unit='nights') as tb:
        pairs = night_tracklets(detections, linker_kw.get('tracklet_kw'), linker_kw.get('cross_station', False),
                                linker_kw.get('max_baseline', 0.0), workers=nw,
                                callback=lambda k, n: tb.update(k, f'{k}/{n} nights'))
    print(f'tracklets: {len(pairs):,} from {len(detections):,} detections in {nn} nights '
          f'({time.time() - t0:.0f}s, {nw} processes); {what}', flush=True)
    if (rate_bands or 1) <= 1 and rate_edges is None:
        return [pairs]
    from . import geometry as ge
    u = ge.radec_to_ecliptic_unit(np, detections.RA.values, detections.DEC.values)
    rates = pair_rates(u, detections.time.values.astype(float), pairs)
    tk = linker_kw.get('tracklet_kw') or {}
    rng = (tk.get('ratemin_deg', 1e-3), tk.get('ratemax_deg', 3.0))
    edges = rate_band_edges(rates, rate_bands, rate_edges, rng)
    bands = split_rate_bands(pairs, rates, edges, rate_overlap)
    for k, (pb, (lo, hi)) in enumerate(bands):
        print(f'  rate band {k + 1}/{len(bands)}: {lo:.4g}-{hi:.4g} deg/day, {len(pb):,} tracklets', flush=True)
    return [pb for pb, _ in bands]


#: detection columns the linker reads; the rest stays in the main process
LINK_COLUMNS = ('obsId', 'time', 'RA', 'DEC', 'night', 'station', 'x_obs', 'y_obs', 'z_obs', 'sigma_arcsec')


def share_arrays(detections, bands, directory=None):
    """Write the linker's detection columns and the tracklets of every band as .npy files, so that worker
    processes memory-map them (one copy in the page cache) instead of each receiving a pickled copy.
    Returns the directory (a new temporary one unless given)."""
    import tempfile
    d = directory or tempfile.mkdtemp(prefix='heliolinc_shared_')
    os.makedirs(d, exist_ok=True)
    for c in LINK_COLUMNS:
        if c in detections:
            np.save(os.path.join(d, f'det_{c}.npy'), detections[c].to_numpy(), allow_pickle=True)
    for k, pb in enumerate(bands):
        np.save(os.path.join(d, f'pairs_{k}.npy'), np.ascontiguousarray(pb, dtype=np.int64))
    return d


def load_shared(directory):
    """(dict of detection columns, list of band pair arrays), memory-mapped from `share_arrays` output."""
    cols, bands = {}, []
    for c in LINK_COLUMNS:
        f = os.path.join(directory, f'det_{c}.npy')
        if os.path.exists(f):
            try:
                cols[c] = np.load(f, mmap_mode='r')
            except ValueError:                      # object columns (text ids) cannot be memory-mapped
                cols[c] = np.load(f, allow_pickle=True)
    k = 0
    while os.path.exists(os.path.join(directory, f'pairs_{k}.npy')):
        bands.append(np.load(os.path.join(directory, f'pairs_{k}.npy'), mmap_mode='r'))
        k += 1
    return cols, bands


_COLS = None
_PAIRS = None
_USE_GPU = False


def _init(shared_dir, devq=None, use_gpu=False):
    """Pool worker setup: memory-mapped detections and tracklets; with `devq`, take one GPU id and use it."""
    global _COLS, _PAIRS, _USE_GPU
    _COLS, _PAIRS = load_shared(shared_dir)
    _USE_GPU = use_gpu
    if devq is not None:
        from .backend import use_device
        use_device(devq.get())


def _run_window(args):
    """One window in a worker: copy only its detections and tracklets out of the shared arrays."""
    start, window_nights, hyps, chi2_iters, chi2_max, kw = args
    night = np.asarray(_COLS['night'])
    rows = np.flatnonzero((night >= start) & (night < start + window_nights))
    sub = pd.DataFrame({c: np.asarray(a[rows]) for c, a in _COLS.items()})
    bands = [window_tracklets(pb, rows) for pb in _PAIRS]
    return link_window(sub, start, window_nights, hyps, Backend(_USE_GPU), chi2_iters, chi2_max,
                       tracklets=bands, **kw)


def rolling(detections, window_nights=14, step_nights=1, hypotheses=None, chi2_iters=100, chi2_max=None,
            merge='union', merge_chi2=10.0, backend=None, workers=1, verbose=False, progress=None,
            progress_interval=30.0, tracklet_workers=0, rate_bands=1, rate_edges=None, rate_overlap=0.5,
            gpus=None, **linker_kw):
    """Link a long data set in rolling windows.

    Every window spans `window_nights` consecutive `night` labels and is shifted by `step_nights`.
    Each window is linked on its own, with its own reference epoch (the middle of the window), and the
    linkages of all windows are merged with `merge_windows`.

    Args:
        detections: detections in the input format; `night` labels should count calendar nights.
        window_nights: window length in nights.
        step_nights: shift between consecutive windows in nights.
        hypotheses: (r, rdot) list; default `hypothesis_grid()`.
        chi2_iters: fit iterations per window.
        chi2_max: drop linkages with chi2_red at or above this in each window (None keeps all).
        merge: 'union' (default): 'subset' merging, then `union_refit` joins overlapping linkages of one object
            into a single refitted arc. 'subset', 'exact' or 'none': see `merge_windows`.
        merge_chi2: quality threshold for subset removal.
        backend: `Backend`; on a GPU, windows run one after another.
        workers: CPU processes; windows are distributed over them.
        verbose: print one line per window.
        progress: progress display with ETA on stderr: 'auto', 'bar', 'log' or None/'off'. Counts windows; in a
            single process it also follows the hypotheses and the fit inside the current window.
        progress_interval: seconds between lines in 'log' mode.
        tracklet_workers: processes for building the tracklets of all nights once, before the windows
            (0: all CPUs). Every window then reuses the pairs of its nights.
        rate_bands, rate_edges, rate_overlap: link the tracklets in rate bands, one after another inside each
            window, to bound memory; see `build_tracklets`.
        gpus: list of CUDA device ids; with more than one, windows are spread over them, one process per GPU.
        **linker_kw: passed to `HelioLinC` (cr, light_time, cross_station, ...).

    Returns:
        DataFrame in the output format plus `window_start`, `window_end`, and (unless merge='none')
        `n_windows`, plus `n_merged` for merge='union', sorted by chi2_red.
    """
    hyps = list(hypotheses) if hypotheses is not None else hypothesis_grid()
    detections = detections.reset_index(drop=True)
    starts = window_starts(detections.night.values, window_nights, step_nights)
    B = backend or Backend()
    t0 = time.time()
    linker_kw.pop('tracklets', None)
    linker_kw.pop('tracklet_workers', None)
    pairs = build_tracklets(detections, linker_kw, tracklet_workers, rate_bands, rate_edges, rate_overlap,
                            progress, progress_interval)
    multi_gpu = B.gpu and gpus is not None and len(gpus) > 1
    if B.gpu:
        from .linker import auto_batch_pairs
        bp = linker_kw.get('batch_pairs', 'auto')
        bp = auto_batch_pairs(B) if bp == 'auto' else bp
        if bp:
            print(f'GPU batches of at most {bp:,} tracklets per hypothesis', flush=True)
    jobs = [(s, window_nights, hyps, chi2_iters, chi2_max, linker_kw) for s in starts]
    bar = Progress(len(starts), 'windows', progress, interval=progress_interval, unit='windows')
    nlink = 0
    if not multi_gpu and (B.gpu or workers <= 1):
        results = []
        for n, s in enumerate(starts):
            head = f'window {n + 1}/{len(starts)} nights {s}-{s + window_nights - 1}'

            def cb(stage, done, total, info, n=n, head=head):
                frac = 0.9*done/total if stage == 'hypotheses' else 0.9 + 0.1*done/total
                what = f'hyp {done}/{total}, {info}' if stage == 'hypotheses' else info
                bar.update(n + frac, f'{head}: {what}; {nlink} linkages so far')
            results.append(link_window(detections, s, window_nights, hyps, B, chi2_iters, chi2_max,
                                       callback=cb if bar.enabled else None, tracklets=pairs, **linker_kw))
            nlink += len(results[-1])
            bar.update(n + 1, f'{head} done; {nlink} linkages so far', force=bar.mode == 'bar')
            if verbose:
                bar.write(f'{head}: {len(results[-1])} linkages, {time.time() - t0:.0f}s')
    else:
        from multiprocessing import get_context
        ctx = get_context('spawn')
        if multi_gpu:
            nproc, devq = len(gpus), ctx.Queue()
            for g in gpus:
                devq.put(g)
            what = f'{nproc} GPUs {",".join(map(str, gpus))}'
        else:
            nproc, devq, what = workers, None, f'{workers} processes'
        print(f'windows spread over {what}', flush=True)
        import shutil
        shared = share_arrays(detections, pairs)
        try:
            with ctx.Pool(nproc, initializer=_init, initargs=(shared, devq, multi_gpu)) as pool:
                results = []
                for n, r in enumerate(pool.imap(_run_window, jobs)):
                    results.append(r)
                    nlink += len(r)
                    bar.update(n + 1, f'{nlink} linkages so far ({what})')
                    if verbose:
                        bar.write(f'window {n + 1}/{len(starts)}: {len(r)} linkages, {time.time() - t0:.0f}s')
        finally:
            shutil.rmtree(shared, ignore_errors=True)
    bar.close()
    if merge == 'union':
        df = merge_windows(results, 'subset', merge_chi2)
        return union_refit(detections, df, merge_chi2, chi2_iters, B, progress, progress_interval)
    return merge_windows(results, merge, merge_chi2)
