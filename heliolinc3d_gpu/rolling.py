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
from .tracklets import (night_tracklets, window_tracklets, pair_rates, rate_band_edges, split_rate_bands,
                        TrackletStore, build_store)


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
    the window takes its share of them instead of pairing its nights again. A list of such arrays (rate bands)
    links every band in turn and merges the candidates of all bands before the fit. A `TrackletStore` (detections
    sorted by night) gives memory-mapped slices of every band, read batch by batch.
    """
    night = detections.night.values
    rows = np.flatnonzero((night >= start) & (night < start + window_nights))
    if not len(rows):
        return pd.DataFrame()
    store = isinstance(tracklets, TrackletStore)
    if store:
        r0 = int(rows[0])
        if int(rows[-1]) - r0 + 1 != len(rows):
            raise ValueError('a TrackletStore needs detections sorted by night')
        sub = detections.iloc[r0:r0 + len(rows)]
        bands = tracklets.window(start, start + window_nights - 1)
    else:
        sub = detections.iloc[rows]
        bands = tracklets if isinstance(tracklets, list) else [tracklets]
    if sub.night.nunique() < linker_kw.get('min_nights', 3):
        return pd.DataFrame()
    return _link_bands(sub, bands, r0 if store else None, rows, start, window_nights, hypotheses, backend,
                       chi2_iters, chi2_max, callback, linker_kw)


def _link_bands(sub, bands, offset, rows, start, window_nights, hypotheses, backend, chi2_iters, chi2_max,
                callback, linker_kw):
    """Link the window `sub` band by band. offset: store slices hold global indices (subtract offset);
    None: plain global pair arrays, cut out with `window_tracklets(pb, rows)`."""
    nh = len(hypotheses)*len(bands)
    cands, L = [], None
    for b, pb in enumerate(bands):
        if pb is None:
            kw = dict(linker_kw)
        elif offset is not None:
            kw = dict(linker_kw, tracklets=pb, tracklet_offset=offset)
        else:
            kw = dict(linker_kw, tracklets=window_tracklets(pb, rows))
        L = None                                            # free the previous band's device arrays first
        L = HelioLinC(sub, backend=backend, **kw)
        tag = f'band {b + 1}/{len(bands)}, ' if len(bands) > 1 else ''
        with np.errstate(all='ignore'):
            for k, (r, rd) in enumerate(hypotheses):
                cands.append(L.link_hypothesis(float(r), float(rd)))
                if callback is not None:
                    callback('hypotheses', b*len(hypotheses) + k + 1, nh, f'{tag}{L.ntracklets} tracklets')
    return _finish(L, cands, start, window_nights, chi2_iters, chi2_max, callback)


def _finish(L, cands, start, window_nights, chi2_iters, chi2_max, callback=None):
    """Merge the candidate lists of a window (in hypothesis order), fit and rank them, cut at chi2_max."""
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
                    progress=None, progress_interval=30.0, what='reused by every window', directory=None):
    """Tracklets of all nights, built once (parallel over nights) into an on-disk `TrackletStore` in `directory`
    (a new directory in TMPDIR if None), split into rate bands: `rate_edges` [deg/day], or `rate_bands` bands
    with equal numbers of tracklets; neighbouring bands overlap by the factor 1 + rate_overlap.
    `detections` must be sorted by night. The caller removes the directory (`store.directory`) when done.
    """
    import tempfile
    t0 = time.time()
    nw = workers if workers and workers > 0 else (os.cpu_count() or 1)
    nn = detections.night.nunique()
    d = directory or tempfile.mkdtemp(prefix='heliolinc_tracklets_')
    try:
        with Progress(nn, f'tracklets ({nw} processes)', progress, interval=progress_interval, unit='nights') as tb:
            store = build_store(detections, d, linker_kw.get('tracklet_kw'), linker_kw.get('cross_station', False),
                                linker_kw.get('max_baseline', 0.0), workers=nw, rate_bands=rate_bands,
                                rate_edges=rate_edges, rate_overlap=rate_overlap,
                                callback=lambda k, n: tb.update(k, f'{k}/{n} nights'))
    except BaseException:
        if directory is None:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        raise
    print(f'tracklets: {store.n_unique:,} from {len(detections):,} detections in {nn} nights '
          f'({time.time() - t0:.0f}s, {nw} processes, on disk in {d}); {what}', flush=True)
    if len(store) > 1:
        for k, (b, (lo, hi)) in enumerate(zip(store.bands, store.band_limits)):
            print(f'  rate band {k + 1}/{len(store)}: {lo:.4g}-{hi:.4g} deg/day, {len(b):,} tracklets', flush=True)
    return store


#: detection columns the linker reads; the rest stays in the main process
LINK_COLUMNS = ('obsId', 'time', 'RA', 'DEC', 'night', 'station', 'x_obs', 'y_obs', 'z_obs', 'sigma_arcsec')


def share_arrays(detections, bands=(), directory=None):
    """Write the linker's detection columns (and any in-memory tracklet `bands`) as .npy files, so that worker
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
_PQ = None
_POLL = 5.0                     # seconds between progress refreshes while waiting for windows from a pool


def _init(shared_dir, devq=None, use_gpu=False, progq=None):
    """Pool worker setup: memory-mapped detections and tracklet store; with `devq`, take one GPU id and use it;
    with `progq`, report every finished hypothesis and fit iteration of a window to the main process."""
    global _COLS, _PAIRS, _USE_GPU, _PQ
    _COLS, _ = load_shared(shared_dir)
    _PAIRS = TrackletStore.open(shared_dir)
    _USE_GPU = use_gpu
    _PQ = progq
    if devq is not None:
        from .backend import use_device
        use_device(devq.get())


def _run_window(args):
    """One window in a worker: copy only its detections and tracklets out of the shared arrays."""
    start, window_nights, hyps, chi2_iters, chi2_max, kw = args
    night = _COLS['night']
    r0, r1 = (int(x) for x in np.searchsorted(night, [start, start + window_nights]))
    if r1 <= r0:
        return pd.DataFrame()
    sub = pd.DataFrame({c: np.array(a[r0:r1]) for c, a in _COLS.items()})
    if sub.night.nunique() < kw.get('min_nights', 3):
        return pd.DataFrame()
    bands = _PAIRS.window(start, start + window_nights - 1)
    cb = None
    if _PQ is not None:
        def cb(stage, done, total, info):
            _PQ.put((start, stage, done, total, info))
    return _link_bands(sub, bands, r0, None, start, window_nights, hyps, Backend(_USE_GPU), chi2_iters, chi2_max,
                       cb, kw)


_LC = {}


def _window_sub(start, window_nights, kw):
    """(detections of one window as a DataFrame, first row) from the shared arrays; (None, r0) if it cannot
    give linkages."""
    night = _COLS['night']
    r0, r1 = (int(x) for x in np.searchsorted(night, [start, start + window_nights]))
    if r1 <= r0:
        return None, r0
    sub = pd.DataFrame({c: np.array(a[r0:r1]) for c, a in _COLS.items()})
    if sub.night.nunique() < kw.get('min_nights', 3):
        return None, r0
    return sub, r0


def _run_hypotheses(args):
    """Hypothesis chunk of one window and rate band in a worker -> one candidate list per hypothesis.
    A worker keeps the linker of its last (window, band), so consecutive chunks of it do not rebuild it."""
    start, window_nights, band, hyps, kw = args
    key = (start, window_nights, band)
    if _LC.get('key') != key:
        _LC.clear()                                     # free the previous linker first
        sub, r0 = _window_sub(start, window_nights, kw)
        L = None
        if sub is not None:
            pb = _PAIRS.window(start, start + window_nights - 1)[band]
            L = HelioLinC(sub, backend=Backend(_USE_GPU), **dict(kw, tracklets=pb, tracklet_offset=r0))
        _LC.update(key=key, L=L)
    L = _LC['L']
    if L is None:
        return []
    with np.errstate(all='ignore'):
        return [L.link_hypothesis(float(r), float(rd)) for r, rd in hyps]


def _run_finish(args):
    """Merge, fit and rank the candidates of one window in a worker."""
    start, window_nights, cands, chi2_iters, chi2_max, kw = args
    sub, _ = _window_sub(start, window_nights, kw)
    if sub is None or not cands:
        return pd.DataFrame()
    L = HelioLinC(sub, backend=Backend(_USE_GPU), **dict(kw, tracklets=np.zeros((0, 2), np.int64),
                                                          tracklet_offset=0))
    return _finish(L, cands, start, window_nights, chi2_iters, chi2_max)


def hypothesis_chunks(n_windows, n_bands, n_hyps, workers, split='auto'):
    """Number of chunks the hypotheses of every window (and rate band) are cut into for `workers` processes.

    'auto': 1 (whole windows, one per job) when there are at least 4 jobs per worker anyway, otherwise as many
    chunks as give about 4 jobs per worker. An integer gives that number of chunks (1: never split).
    Capped at `n_hyps`.
    """
    if split == 'auto':
        jobs = max(1, n_windows*n_bands)
        k = 1 if jobs >= 4*workers else -(-4*workers//jobs)
    else:
        k = int(split)
    return max(1, min(int(k), n_hyps))


def rolling(detections, window_nights=14, step_nights=1, hypotheses=None, chi2_iters=100, chi2_max=None,
            merge='union', merge_chi2=10.0, backend=None, workers=1, verbose=False, progress=None,
            progress_interval=30.0, tracklet_workers=0, rate_bands=1, rate_edges=None, rate_overlap=0.5,
            gpus=None, hyp_split='auto', **linker_kw):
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
        workers: CPU processes; windows are distributed over them, and when there are fewer windows than
            about 4 per worker, the hypotheses of every window are split over them too (`hyp_split`).
        verbose: print one line per window.
        progress: progress display with ETA on stderr: 'auto', 'bar', 'log' or None/'off'. Counts windows; in a
            single process it also follows the hypotheses and the fit inside the current window.
        progress_interval: seconds between lines in 'log' mode.
        tracklet_workers: processes for building the tracklets of all nights once, before the windows
            (0: all CPUs). Every window then reuses the pairs of its nights.
        rate_bands: number of equal-count rate bands; the tracklets of each band are linked one after another
            inside each window, to bound memory (see `build_tracklets`).
        rate_edges: explicit band edges [deg/day], instead of `rate_bands`.
        rate_overlap: fractional overlap of neighbouring bands (default 0.5).
        gpus: list of CUDA device ids; with more than one, windows are spread over them, one process per GPU.
        hyp_split: CPU processes only: 'auto' or the number of chunks the hypotheses of every window are cut
            into (see `hypothesis_chunks`; 1 never splits). The chunks run on any worker; the candidates of a
            window are then merged in hypothesis order and fitted in one job, so the result is the same as
            without splitting.
        **linker_kw: passed to `HelioLinC` (cr, light_time, cross_station, ...).

    Returns:
        DataFrame in the output format plus `window_start`, `window_end`, and (unless merge='none')
        `n_windows`, plus `n_merged` for merge='union', sorted by chi2_red.
    """
    import shutil
    hyps = list(hypotheses) if hypotheses is not None else hypothesis_grid()
    # night order makes every window a contiguous block of rows and of the on-disk tracklets
    detections = detections.sort_values('night', kind='stable').reset_index(drop=True)
    starts = window_starts(detections.night.values, window_nights, step_nights)
    B = backend or Backend()
    t0 = time.time()
    linker_kw.pop('tracklets', None)
    linker_kw.pop('tracklet_workers', None)
    pairs = build_tracklets(detections, linker_kw, tracklet_workers, rate_bands, rate_edges, rate_overlap,
                            progress, progress_interval)
    try:
        return _rolling(detections, pairs, starts, hyps, window_nights, chi2_iters, chi2_max, merge, merge_chi2, B,
                        workers, verbose, progress, progress_interval, gpus, t0, linker_kw, hyp_split)
    finally:
        shutil.rmtree(pairs.directory, ignore_errors=True)


def _rolling(detections, pairs, starts, hyps, window_nights, chi2_iters, chi2_max, merge, merge_chi2, B, workers,
             verbose, progress, progress_interval, gpus, t0, linker_kw, hyp_split='auto'):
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
                frac = window_fraction(stage, done, total)
                what = f'hyp {done}/{total}, {info}' if stage == 'hypotheses' else info
                bar.update(n + frac, f'{head}: {what}; {nlink} linkages so far')
            results.append(link_window(detections, s, window_nights, hyps, B, chi2_iters, chi2_max,
                                       callback=cb if bar.enabled else None, tracklets=pairs, **linker_kw))
            nlink += len(results[-1])
            bar.update(n + 1, f'{head} done; {nlink} linkages so far', force=bar.mode == 'bar')
            if verbose:
                bar.write(f'{head}: {len(results[-1])} linkages, {time.time() - t0:.0f}s')
    elif not multi_gpu and hypothesis_chunks(len(starts), len(pairs.bands), len(hyps), workers, hyp_split) > 1:
        results = _rolling_split(detections, pairs, starts, hyps, window_nights, chi2_iters, chi2_max, workers,
                                 verbose, bar, t0, linker_kw, hyp_split)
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
        shared = share_arrays(detections, (), pairs.directory)       # detection columns next to the tracklets
        progq = ctx.Queue() if bar.enabled else None
        with ctx.Pool(nproc, initializer=_init, initargs=(shared, devq, multi_gpu, progq)) as pool:
            results = _collect_windows(pool.imap(_run_window, jobs), starts, window_nights, progq, bar, what, verbose,
                                       t0)
    bar.close()
    if merge == 'union':
        df = merge_windows(results, 'subset', merge_chi2)
        return union_refit(detections, df, merge_chi2, chi2_iters, B, progress, progress_interval)
    return merge_windows(results, merge, merge_chi2)


def window_fraction(stage, done, total):
    """Fraction of a window done after `done` of `total` steps of `stage` ('hypotheses': 90%, 'chi2': 10%)."""
    total = max(total, 1)
    return 0.9*done/total if stage == 'hypotheses' else 0.9 + 0.1*done/total


def _collect_windows(it, starts, window_nights, progq, bar, what, verbose, t0):
    """Window results from the pool iterator `it`, in window order. While waiting, read the workers' per-hypothesis
    reports from `progq` and show finished windows plus the done fraction of every running window, so the ETA
    moves from the first hypotheses on, not only when a window finishes."""
    from multiprocessing import TimeoutError as MPTimeout
    from queue import Empty
    results, active, finished, nlink = [], {}, set(), 0

    def drain():
        if progq is None:
            return
        while True:
            try:
                s, stage, done, total, info = progq.get_nowait()
            except Empty:
                return
            except (EOFError, OSError):
                return
            if s in finished:                       # a late report of a window already collected
                continue
            active[s] = (window_fraction(stage, done, total),
                         f'hyp {done}/{total}' if stage == 'hypotheses' else 'chi2 fit')

    def show(force=False):
        run = ', '.join(f'{s}-{s + window_nights - 1}: {txt}' for s, (_, txt) in sorted(active.items()))
        bar.update(len(results) + sum(f for f, _ in active.values()),
                   f'{len(results)}/{len(starts)} windows done, {nlink} linkages so far ({what})'
                   + (f'; running nights {run}' if run else ''), force=force)

    while len(results) < len(starts):
        try:
            r = it.next(timeout=_POLL)
        except MPTimeout:
            drain()
            show()
            continue
        drain()
        finished.add(starts[len(results)])
        active.pop(starts[len(results)], None)
        results.append(r)
        nlink += len(r)
        show(force=bar.mode == 'bar')
        if verbose:
            bar.write(f'window {len(results)}/{len(starts)}: {len(r)} linkages, {time.time() - t0:.0f}s')
    return results


def _rolling_split(detections, pairs, starts, hyps, window_nights, chi2_iters, chi2_max, workers, verbose, bar, t0,
                   linker_kw, hyp_split):
    """CPU processes over hypothesis chunks of every window and band; each window is fitted as soon as all of its
    chunks are in. Returns the per-window results in window order."""
    from multiprocessing import get_context
    nb = len(pairs.bands)
    k = hypothesis_chunks(len(starts), nb, len(hyps), workers, hyp_split)
    size = -(-len(hyps)//k)
    chunks = [hyps[i:i + size] for i in range(0, len(hyps), size)]
    jobs = [(w, b, c) for w in range(len(starts)) for b in range(nb) for c in range(len(chunks))]
    per_window = nb*len(chunks)
    print(f'windows x hypotheses spread over {workers} processes: {len(starts)} windows'
          + (f' x {nb} rate bands' if nb > 1 else '') + f' x {len(chunks)} hypothesis chunks of <= {size}',
          flush=True)
    shared = share_arrays(detections, (), pairs.directory)
    ctx = get_context('spawn')
    got = [{} for _ in starts]
    fits = {}
    nlink = 0
    with ctx.Pool(workers, initializer=_init, initargs=(shared, None, False)) as pool:
        args = [(starts[w], window_nights, b, chunks[c], linker_kw) for w, b, c in jobs]
        for n, (j, cands) in enumerate(pool.imap_unordered(_indexed_hypotheses, list(enumerate(args)))):
            w, b, c = jobs[j]
            got[w][(b, c)] = cands
            if len(got[w]) == per_window:                    # all chunks in: fit this window on a free worker
                cl = [x for key in sorted(got[w]) for x in got[w][key]]
                got[w] = None
                fits[w] = pool.apply_async(_run_finish, ((starts[w], window_nights, cl, chi2_iters, chi2_max,
                                                          linker_kw),))
            bar.update(len(starts)*(n + 1)/len(jobs)*0.9,
                       f'{n + 1}/{len(jobs)} hypothesis chunks, {len(fits)} windows fitting or fitted')
        results = []
        for w in range(len(starts)):
            results.append(fits[w].get())
            nlink += len(results[-1])
            bar.update(0.9*len(starts) + 0.1*(w + 1), f'{w + 1}/{len(starts)} windows fitted; {nlink} linkages so far')
            if verbose:
                bar.write(f'window {w + 1}/{len(starts)}: {len(results[-1])} linkages, {time.time() - t0:.0f}s')
    return results


def _indexed_hypotheses(arg):
    j, a = arg
    return j, _run_hypotheses(a)
