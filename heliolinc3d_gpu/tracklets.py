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


# ----------------------------------------------------------------------------------- on-disk tracklet store

class TrackletStore:
    """Tracklets of a whole data set on disk, memory-mapped, optionally split into rate bands.

    Detections must be sorted by `night` (positional indices). Every band is one int64 (m, 2) file of pairs in
    night order, with a table of the pair range [start, end) of every night, so a rolling window is a contiguous
    slice of the file: nothing is copied into memory until a batch is read. Worker processes open the same files
    (`TrackletStore.open(directory)`), so all of them share one copy in the page cache.
    """

    def __init__(self, directory, bands, nights, ranges, band_limits, n_unique=None):
        self.directory, self.bands, self.nights = directory, bands, nights
        self.n_unique = int(n_unique) if n_unique is not None else int(sum(len(b) for b in bands))
        self.ranges, self.band_limits = ranges, band_limits      # ranges[b]: (n_nights, 2) starts/ends

    def __len__(self):
        return len(self.bands)

    @property
    def total(self):
        return int(sum(len(b) for b in self.bands))

    def window(self, night_lo, night_hi):
        """Views (memory-mapped slices) of every band holding the pairs of nights night_lo..night_hi."""
        k = np.flatnonzero((self.nights >= night_lo) & (self.nights <= night_hi))
        if not len(k):
            return [b[0:0] for b in self.bands]
        return [b[int(r[k[0], 0]):int(r[k[-1], 1])] for b, r in zip(self.bands, self.ranges)]

    @staticmethod
    def open(directory):
        meta = np.load(os.path.join(directory, 'tracklets_meta.npz'))
        nights, nb = meta['nights'], int(meta['n_bands'])
        bands, ranges = [], []
        for b in range(nb):
            r = meta[f'ranges_{b}']
            n = int(r[-1, 1]) if len(r) else 0
            f = os.path.join(directory, f'pairs_{b}.bin')
            bands.append(np.memmap(f, dtype=np.int64, mode='r', shape=(n, 2)) if n else np.zeros((0, 2), np.int64))
            ranges.append(r)
        return TrackletStore(directory, bands, nights, ranges, meta['band_limits'], meta['n_unique'])


_SPLIT_CHUNK = 10_000_000


def _split_open(common):
    directory, total, limits, cdt = common
    pairs = np.memmap(os.path.join(directory, 'pairs_all.bin'), dtype=np.int64, mode='r', shape=(total, 2))
    codes = np.memmap(os.path.join(directory, '_codes.bin'), dtype=np.dtype(cdt), mode='r+', shape=(max(total, 1),))
    return pairs, codes


def _split_count_job(args):
    """Pass A of the band split: band bit mask of every tracklet in rows c0:c1, and the count per band."""
    common, c0, c1 = args
    directory, total, limits, cdt = common
    pairs, codes = _split_open(common)
    u = np.load(os.path.join(directory, '_u.npy'), mmap_mode='r')
    t = np.load(os.path.join(directory, '_t.npy'), mmap_mode='r')
    p = np.asarray(pairs[c0:c1])
    r = pair_rates(u, t, p)
    code = np.zeros(len(p), np.dtype(cdt))
    n = np.zeros(len(limits), np.int64)
    for b, (lo, hi) in enumerate(limits):
        m = (r >= lo) & (r <= hi)
        code[m] |= np.dtype(cdt).type(1 << b)
        n[b] = int(m.sum())
    codes[c0:c1] = code
    codes.flush()
    return n


def _split_write_job(args):
    """Pass B of the band split: copy the tracklets of rows c0:c1 to their offsets in every band file."""
    common, btot, c0, c1, offs = args
    directory = common[0]
    pairs, codes = _split_open(common)
    p = np.asarray(pairs[c0:c1])
    code = np.asarray(codes[c0:c1])
    for b in range(len(btot)):
        q = p[(code >> b) & 1 == 1]
        if not len(q):
            continue
        out = np.memmap(os.path.join(directory, f'pairs_{b}.bin'), dtype=np.int64, mode='r+',
                        shape=(int(btot[b]), 2))
        out[int(offs[b]):int(offs[b]) + len(q)] = q
        out.flush()
        del out


def build_store(detections, directory, tracklet_kw=None, cross_station=False, max_baseline=0.0, workers=1,
                rate_bands=1, rate_edges=None, rate_overlap=0.5, callback=None, sample=20_000_000):
    """Build the tracklets of all nights in parallel and write them to `directory` as a `TrackletStore`.

    Every worker sorts its night and writes it to its own file (largest nights first); the files are joined in
    night order at the end, so the main process never receives or sorts pairs. With rate bands, the band edges
    come from the rates of a random sample of up to `sample` tracklets (equal counts per band) or from
    `rate_edges`; a second pass over the file writes every band's file. `detections` must be
    sorted by night.
    """
    from . import geometry as ge
    os.makedirs(directory, exist_ok=True)
    d = detections
    night = d.night.values.astype(np.int64)
    if len(night) and np.any(np.diff(night) < 0):
        raise ValueError('build_store needs detections sorted by night')
    u = ge.radec_to_ecliptic_unit(np, d.RA.values, d.DEC.values)
    t = d.time.values.astype(float)
    st = (d.station.values if 'station' in d else np.zeros(len(d))).astype(np.int64)
    obs = d[['x_obs', 'y_obs', 'z_obs']].values.astype(float)
    tk = dict(dtmin=5/1440, dtmax=2/24, ratemax_deg=3.0, ratemin_deg=1e-3, rho_floor=0.05)
    tk.update(tracklet_kw or {})
    kw = dict(tk, cross_station=cross_station, max_baseline=max_baseline)
    nights = np.unique(night)
    bounds = np.searchsorted(night, np.r_[nights, nights[-1] + 1]) if len(nights) else np.zeros(1, np.int64)
    groups = []                                   # (night, rows) per night; stations are split inside the job
    for k, n in enumerate(nights):
        groups.append((n, np.arange(bounds[k], bounds[k + 1])))

    if not workers or workers < 0:
        workers = os.cpu_count() or 1
    # Every worker sorts its night and writes it to a file of its own, returning only the count: the main process
    # never receives or sorts pairs (up to 0.3.11 it did both for every night, pickled through one pipe, so it ran
    # at 100% while the workers waited to hand over their results). Largest nights go first (shortest tail).
    nightdir = os.path.join(directory, '_nights')
    os.makedirs(nightdir, exist_ok=True)
    order = sorted(range(len(groups)), key=lambda k: -len(groups[k][1]))

    def jobs():
        for k in order:
            g = groups[k][1]
            yield k, os.path.join(nightdir, f'night_{k}.bin'), g, u[g], t[g], st[g], obs[g], kw

    allf = os.path.join(directory, 'pairs_all.bin')
    counts = [0]*len(groups)
    try:
        if workers > 1 and len(groups) > 1:
            from multiprocessing import get_context
            with get_context('spawn').Pool(min(workers, len(groups))) as pool:
                for done, (k, m) in enumerate(pool.imap_unordered(_night_file_job, jobs()), 1):
                    counts[k] = m
                    if callback is not None:
                        callback(done, len(groups))
        else:
            for done, job in enumerate(jobs(), 1):
                k, m = _night_file_job(job)
                counts[k] = m
                if callback is not None:
                    callback(done, len(groups))
        _concat_nights(allf, [os.path.join(nightdir, f'night_{k}.bin') for k in range(len(groups))], counts,
                       threads=min(8, workers))
    finally:
        import shutil
        shutil.rmtree(nightdir, ignore_errors=True)
    ends = np.cumsum(counts, dtype=np.int64)
    ranges_all = np.stack([ends - np.asarray(counts, np.int64), ends], 1) if counts else np.zeros((0, 2), np.int64)
    total = int(ends[-1]) if len(ends) else 0
    allp = np.memmap(allf, dtype=np.int64, mode='r', shape=(total, 2)) if total else np.zeros((0, 2), np.int64)
    if (rate_bands or 1) <= 1 and rate_edges is None:
        os.replace(allf, os.path.join(directory, 'pairs_0.bin'))
        limits = np.array([[tk['ratemin_deg'], tk['ratemax_deg']]])
        np.savez(os.path.join(directory, 'tracklets_meta.npz'), nights=nights, n_bands=1, ranges_0=ranges_all,
                 band_limits=limits, n_unique=total)
        return TrackletStore.open(directory)
    # band edges from a sample of rates
    rng = np.random.default_rng(0)
    smp = np.sort(rng.choice(total, size=min(sample, total), replace=False)) if total else np.zeros(0, np.int64)
    srates = pair_rates(u, t, np.asarray(allp[smp])) if len(smp) else np.zeros(0)
    edges = rate_band_edges(srates, rate_bands, rate_edges, (tk['ratemin_deg'], tk['ratemax_deg']))
    limits = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k]/(1 + rate_overlap), edges[k + 1]*(1 + rate_overlap)
        limits.append((edges[0] if k == 0 else lo, edges[-1] if k == len(edges) - 2 else hi))
    limits = np.array(limits)
    nb = len(limits)
    if nb > 64:
        raise ValueError('at most 64 rate bands')
    del allp
    # band split in parallel: pass A marks the bands of every tracklet (bit mask) and counts them per chunk,
    # pass B copies every chunk's tracklets to its place in the band files.
    np.save(os.path.join(directory, '_u.npy'), u)
    np.save(os.path.join(directory, '_t.npy'), t)
    code_dtype = np.uint8 if nb <= 8 else np.uint16 if nb <= 16 else np.uint32 if nb <= 32 else np.uint64
    codef = os.path.join(directory, '_codes.bin')
    with open(codef, 'wb') as fh:
        fh.truncate(max(total, 1)*np.dtype(code_dtype).itemsize)
    chunks = [(g, c0, min(int(e), c0 + _SPLIT_CHUNK)) for g, (s, e) in enumerate(ranges_all)
              for c0 in range(int(s), int(e), _SPLIT_CHUNK)]
    common = (directory, total, limits, np.dtype(code_dtype).str)
    nproc = max(1, min(workers, len(chunks)))
    pool = None
    try:
        if nproc > 1:
            from multiprocessing import get_context
            pool = get_context('spawn').Pool(nproc)
            mapper = lambda f, it: pool.imap(f, it)
        else:
            mapper = map
        ccounts = np.array(list(mapper(_split_count_job, [(common, c0, c1) for _, c0, c1 in chunks])),
                           np.int64).reshape(len(chunks), nb)
        btot = ccounts.sum(0)
        for b in range(nb):
            with open(os.path.join(directory, f'pairs_{b}.bin'), 'wb') as fh:
                fh.truncate(int(btot[b])*16)
        offs = np.cumsum(ccounts, 0) - ccounts
        list(mapper(_split_write_job, [(common, btot, c0, c1, offs[k]) for k, (_, c0, c1) in enumerate(chunks)]))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        for f in ('_u.npy', '_t.npy', '_codes.bin'):
            try:
                os.remove(os.path.join(directory, f))
            except OSError:
                pass
    bcounts = np.zeros((nb, len(counts)), np.int64)
    for k, (g, _, _) in enumerate(chunks):
        bcounts[:, g] += ccounts[k]
    os.remove(allf)
    meta = dict(nights=nights, n_bands=nb, band_limits=limits, n_unique=total)
    for b in range(nb):
        e = np.cumsum(bcounts[b])
        meta[f'ranges_{b}'] = np.stack([e - bcounts[b], e], 1)
    np.savez(os.path.join(directory, 'tracklets_meta.npz'), **meta)
    return TrackletStore.open(directory)


def _night_store_job(args):
    """All pairs of one night (every station; cross-station pairs if requested), as global indices."""
    idx, u, t, station, obs, kw = args
    kw = dict(kw)
    cross = kw.pop('cross_station')
    max_baseline = kw.pop('max_baseline')
    if cross:
        p = _night_pairs_kdtree(u, t, station, obs, cross_station=True, max_baseline=max_baseline, **kw)
        return idx[p] if len(p) else np.zeros((0, 2), np.int64)
    out = []
    for s in np.unique(station):
        m = np.flatnonzero(station == s)
        if len(m) < 2:
            continue
        p = _night_pairs_exposures(u[m], t[m], station[m], obs[m], **kw)
        if len(p):
            out.append(idx[m[p]])
    return np.vstack(out) if out else np.zeros((0, 2), np.int64)


def _sort_pairs(p):
    """Pairs sorted by (first, second) index: one sort of a combined int64 key (several times faster than
    `np.lexsort` on hundreds of millions of pairs), `np.lexsort` if the key could overflow."""
    if not len(p):
        return np.zeros((0, 2), np.int64)
    p = np.asarray(p, np.int64)
    lo, hi = int(p.min()), int(p.max())
    base = hi - lo + 1
    if base > 3_000_000_000:                         # base**2 must stay below 2**63
        return np.ascontiguousarray(p[np.lexsort((p[:, 1], p[:, 0]))])
    key = (p[:, 0] - lo)*base + (p[:, 1] - lo)
    del p
    key.sort()
    out = np.empty((len(key), 2), np.int64)
    np.divmod(key, base, out=(out[:, 0], out[:, 1]))
    out += lo
    return out


def _night_file_job(args):
    """Pairs of one night (`_night_store_job`), sorted, written to `path`; returns (night number, count)."""
    k, path, *job = args
    p = _sort_pairs(_night_store_job(tuple(job)))
    with open(path, 'wb') as fh:
        p.tofile(fh)
    return k, len(p)


def _copy_into(src, dst, offset, nbytes):
    """Copy file `src` (nbytes) to byte `offset` of the existing file `dst`, then remove `src`. In-kernel
    (`os.copy_file_range`) where available."""
    with open(src, 'rb') as fi, open(dst, 'r+b') as fo:
        done = 0
        if hasattr(os, 'copy_file_range'):
            try:
                while done < nbytes:
                    n = os.copy_file_range(fi.fileno(), fo.fileno(), nbytes - done, done, offset + done)
                    if n <= 0:
                        break
                    done += n
            except OSError:
                pass
        while done < nbytes:                           # fallback, or the rest after a short copy
            fi.seek(done)
            buf = fi.read(min(1 << 26, nbytes - done))
            if not buf:
                raise IOError(f'{src} is shorter than expected')
            os.pwrite(fo.fileno(), buf, offset + done)
            done += len(buf)
    os.remove(src)


def _concat_nights(dst, files, counts, threads=8):
    """Concatenate the night files (int64 pairs, `counts` each) in order into `dst`, `threads` copies at once,
    removing each night file after its copy (disk use stays near one copy of the tracklets)."""
    sizes = np.asarray(counts, np.int64)*16
    offs = np.cumsum(sizes) - sizes
    with open(dst, 'wb') as fh:
        fh.truncate(int(sizes.sum()))
    jobs = [(f, dst, int(o), int(n)) for f, o, n in zip(files, offs, sizes) if n]
    if threads > 1 and len(jobs) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda a: _copy_into(*a), jobs))
    else:
        for a in jobs:
            _copy_into(*a)
