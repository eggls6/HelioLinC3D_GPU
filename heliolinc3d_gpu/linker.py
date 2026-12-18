"""HelioLinC (r, rdot) linker with pair-once tracklets, both sphere roots, light-time, self-consistent
radial motion, admissible-region pruning, rho-scaled clustering, mean-state filtering and chi^2 ranking.
All per-hypothesis work runs on the array backend (CuPy on GPU, NumPy otherwise)."""
import os
import time
import numpy as np
import pandas as pd
from .backend import Backend
from .constants import GM
from . import geometry as ge
from .propagate import propagate
from .cluster import dbscan
from .stats import trimmed_mean_var
from .tracklets import make_tracklets
from . import chi2 as chi2mod
from .progress import Progress, resolve_mode


#: device memory per tracklet in one batch of a hypothesis [bytes]: pair arrays, the gathered detection
#: vectors, projections and propagation temporaries (about 1-1.7 kB measured with NumPy; with a margin)
BYTES_PER_PAIR = 2000
#: device memory per arrow for clustering [bytes]: 6-D states, indices, grid keys and sort buffers (with a margin)
BYTES_PER_ARROW = 400
#: memory of one stored arrow between batches [bytes]: index, position, velocity, range
ARROW_PART_BYTES = 64
#: tracklets per block of the rate index (see `HelioLinC._build_rate_index`)
RATE_BLOCK = 4096


def _radius_scale(mode, rho_med):
    """Factor applied to `cr` for a hypothesis whose arrows have median topocentric range `rho_med` [au]."""
    if mode in (False, None, 'off'):
        return 1.0
    if mode == 'range':
        return rho_med
    if mode in (True, 'down'):
        return min(1.0, rho_med)
    raise ValueError(f"rho_scaled_radius must be True/'down', 'range' or False/'off', not {mode!r}")


def _index_dtype(n):
    """Smallest of int32/int64 that holds indices 0..n-1."""
    return np.int32 if n < 2**31 else np.int64


def _round_down32(x):
    """float32 values that are <= the float64 input (a lower bound that survives the narrowing)."""
    y = np.asarray(x, np.float64).astype(np.float32)
    up = y.astype(np.float64) > x
    y[up] = np.nextafter(y[up], np.float32(-np.inf))
    return y


def _round_up32(x):
    """float32 values that are >= the float64 input."""
    y = np.asarray(x, np.float64).astype(np.float32)
    dn = y.astype(np.float64) < x
    y[dn] = np.nextafter(y[dn], np.float32(np.inf))
    return y


def auto_batch_pairs(backend, fraction=0.25, cpu_default=10_000_000):
    """Tracklets per batch: `fraction` of the free GPU memory at `BYTES_PER_PAIR`; `cpu_default` on the CPU."""
    try:
        free = backend.free_bytes()
    except Exception:          # stand-in backends without a CUDA runtime
        free = None
    if free is None:
        return cpu_default
    return max(1_000_000, int(fraction*free/BYTES_PER_PAIR))


class HelioLinC:
    """HelioLinC linker for heliocentric (r, rdot) hypotheses.

    Tracklets are built once in the constructor. Each hypothesis then selects, projects, clusters and
    filters arrows on the array backend, and `run` merges the candidates of all hypotheses and ranks them
    by a batched least-squares fit.

    Args:
        detections: DataFrame with `obsId`, `time` [MJD TDB], `RA`, `DEC` [deg, astrometric], `night` (int)
            and the observer's heliocentric ecliptic J2000 position `x_obs`, `y_obs`, `z_obs` [au] for every
            detection. Optional: `station` (int id) and `sigma_arcsec` (astrometric 1-sigma, default 0.1).
        backend: `Backend` to run on. Default: GPU if CuPy finds a CUDA device, otherwise NumPy.
        cr: clustering radius [au] at topocentric range 1 au (see `rho_scaled_radius`).
        min_samples: DBSCAN minimum number of arrows per cluster.
        min_nights: minimum number of distinct nights in a linkage.
        tscale: time scale [days] that converts velocities to positions in the 6-D clustering space.
            Default: a quarter of the observing window.
        rho_scaled_radius: how `cr` scales with the median topocentric range rho of each hypothesis' arrows.
            True or 'down' (default): cr * min(1, rho), smaller for close objects only. 'range': cr * rho, also
            larger for distant objects (Centaurs, Trojans of the giant planets, TNOs), whose arrows spread in
            proportion to their range. False or 'off': cr.
        light_time: iterate the emission time of every detection.
        sc_iter: self-consistency iterations of each arrow's angular momentum in r(t).
        roots: sphere-intercept roots to test: +1 far, -1 near (both matter only for r < observer distance).
        mean_state_var_limit: drop clusters whose position spread (au^2) exceeds this. None keeps all.
        trim: fraction trimmed from each tail for the cluster mean state.
        tracklet_kw: extra keyword arguments for `make_tracklets`.
        cross_station: also pair detections of different stations within a night.
        max_baseline: largest station separation [au] for cross-station pairs.
        tref: reference epoch [MJD]. Default: middle of the window.
        split_levels: a cluster that holds two different detections from one exposure cannot be a single
            object; it is clustered again with half the radius, up to this many times (0 disables).
        tracklets: precomputed (m, 2) pairs of positional indices into `detections` (e.g. from
            `tracklets.window_tracklets`), or a memory-mapped slice of a `TrackletStore` (read batch by batch,
            never copied whole); built here with `make_tracklets` if None.
        tracklet_offset: subtracted from the indices in `tracklets` (a store slice holds indices into the full
            night-sorted detection table; `detections` is then the contiguous window starting at this row).
        tracklet_workers: processes over nights for `make_tracklets` (0: all CPUs).
        batch_pairs: tracklets processed per batch in each hypothesis; 'auto' (default) sizes batches to a
            quarter of the free GPU memory at about 2 kB per tracklet (10 million on the CPU); None or 0: all at once.
            With more tracklets than one batch, the pairs stay in host memory and go to the device batch by
            batch, so device memory for the per-hypothesis arrays is bounded by the batch, not by the number of
            tracklets. Results do not depend on it.
        vinf_max: hyperbolic excess speed [au/day] up to which arrows are admissible. An arrow is kept if its
            heliocentric speed v satisfies v^2 < 2 GM / r + vinf_max^2. The default 0 keeps bound orbits only;
            set it (e.g. 60 km/s = 0.0347 au/day) for dedicated searches for interstellar objects and
            near-parabolic or hyperbolic comets, together with a wider rdot grid.
        rate_index: with more tracklets than one batch, sort the tracklets of every batch by sky rate once
            (`_build_rate_index`), so that each hypothesis streams only the blocks of tracklets that can pass its
            speed pre-selection, in their original order: same arrows, same candidates, less work at large r.
            'auto' (default): on a GPU, when the index (12 bytes per tracklet) fits in a quarter of the free host
            memory; True/'on': always; False/'off': never.
        radial: solution of the radial Kepler equation r'' = -GM/r^2 + h^2/r^3 that places the detections on the
            hypothesis sphere. 'sundman' (default): exact, by Sundman regularisation and Laguerre-Conway iteration
            (`geometry.radial_state_sundman`), valid for any window length. 'rk4': fourth-order Runge-Kutta with
            `rk4_steps` fixed steps.
        rk4_steps: steps of the 'rk4' solution. 'auto' (default): at most `geometry.RK4_MAX_STEP` (0.875) days per
            step over the largest offset of a detection from tref, and at least 8 (8 steps for a 14-night window;
            more for longer windows). An integer fixes the number.
        rho_min: smallest topocentric range [au] of either detection of an arrow (default 0: no limit). When a
            hypothesis sphere passes through the observer (r(t) crossing the observer's heliocentric distance
            during the window), detections near opposition land at ranges of a few hundredths of an au, where
            almost every false tracklet looks like a slow bound object and clustering becomes very expensive.
            0.02 au (about 8 lunar distances) removes that cost and only loses objects closer than that.
    """

    def __init__(self, detections, backend=None, cr=0.002, min_samples=3, min_nights=3, tscale=None,
                 rho_scaled_radius=True, light_time=True, sc_iter=2, roots=(1, -1),
                 mean_state_var_limit=None, trim=0.25, tracklet_kw=None, cross_station=False,
                 max_baseline=0.0, tref=None, split_levels=3, tracklets=None, tracklet_workers=1,
                 batch_pairs='auto', tracklet_offset=0, vinf_max=0.0, rate_index='auto', radial='sundman',
                 rk4_steps='auto', rho_min=0.0):
        self.B = backend or Backend()
        xp = self.xp = self.B.xp
        d = detections.reset_index(drop=True)
        self.obsId = d.obsId.values
        self.night = d.night.values.astype(np.int64)
        self.night0 = self.night - self.night.min() if len(d) else self.night      # night offsets, for counting
        self.night_span = int(self.night0.max()) + 1 if len(d) else 1
        st = d.station.values.astype(np.int64) if 'station' in d else np.zeros(len(d), np.int64)
        sig = d.sigma_arcsec.values if 'sigma_arcsec' in d else np.full(len(d), 0.1)
        u = ge.radec_to_ecliptic_unit(np, d.RA.values, d.DEC.values)
        o = d[['x_obs', 'y_obs', 'z_obs']].values.astype(float)
        t = d.time.values.astype(float)
        self.tref = 0.5*(t.min() + t.max()) if tref is None else tref
        self.tscale = (t.max() - t.min())/4 if tscale is None else tscale
        if radial not in ('sundman', 'rk4'):
            raise ValueError(f"radial must be 'sundman' or 'rk4', not {radial!r}")
        self.radial = radial
        half = float(np.max(np.abs(t - self.tref))) if len(t) else 0.0
        self.rk4_steps = ge.rk4_steps_for(half) if rk4_steps in ('auto', None) else int(rk4_steps)
        self.cr, self.min_samples, self.min_nights = cr, min_samples, min_nights
        _radius_scale(rho_scaled_radius, 1.0)                     # validates the mode
        self.rho_scaled, self.light_time, self.sc_iter, self.roots = rho_scaled_radius, light_time, sc_iter, roots
        self.var_limit, self.trim = mean_state_var_limit, trim
        self.split_levels = split_levels
        # admissible heliocentric speed: v^2 < 2 GM / r + vinf_max^2 (0: bound orbits only)
        self.vinf2 = float(vinf_max)**2
        self.rho_min = float(rho_min or 0.0)
        # exposure id per detection: same station and same time to 0.1 s
        self.expo = np.unique(np.stack([st, np.round(d.time.values*864000).astype(np.int64)], 1), axis=0,
                              return_inverse=True)[1].ravel()
        t0 = time.time()
        if tracklets is None:
            p = make_tracklets(u, t, self.night, st, o, cross_station=cross_station, max_baseline=max_baseline,
                               workers=tracklet_workers, **(tracklet_kw or {}))
        elif isinstance(tracklets, np.memmap):
            p = tracklets
        else:
            p = np.asarray(tracklets, dtype=np.int64).reshape(-1, 2)
        self.p_off = int(tracklet_offset)
        self.t_tracklets = time.time() - t0
        self.ntracklets = len(p)
        # device arrays
        self.u, self.o, self.t = xp.asarray(u), xp.asarray(o), xp.asarray(t)
        self.sig = xp.asarray(np.radians(sig/3600))
        self.p_host = p
        if batch_pairs == 'auto':
            batch_pairs = auto_batch_pairs(self.B)
        self.batch = int(batch_pairs) if batch_pairs and batch_pairs < len(p) else max(len(p), 1)
        self.nbatches = -(-len(p)//self.batch) if len(p) else 0
        self._dev = self._pair_batch(0, len(p)) if self.nbatches == 1 else None   # one batch: keep on device
        self.stats = dict(arrows_eval=0, arrows_adm=0, t_hyp=0.0, splits=0, tiles=0, skipped=0, t_wait_host=0.0,
                          t_batches=0.0, streamed=0, t_rate_index=0.0, hot_arrows=0)
        self.rate_index = rate_index
        self._ri = None                 # rate index (built on first use), see _build_rate_index
        self.max_arrows = None          # arrows clustered at once on the GPU; None: from free memory
        self.max_pairs = None           # neighbour pairs per DBSCAN pass; None: from free memory
        # HELIOLINC_PROFILE=1: one line per hypothesis on stderr with the time in tracklet batches, in waiting
        # for host reads and in clustering
        self.profile = os.environ.get('HELIOLINC_PROFILE', '') not in ('', '0')

    # ---------------------------------------------------------------------------------------------
    def _p(self, idx):
        """Tracklets `idx` (slice or host index array) as local detection indices (int64, in memory)."""
        q = np.asarray(self.p_host[idx], dtype=np.int64)
        return q - self.p_off if self.p_off else q

    def _pair_batch(self, s, e):
        """Device arrays of tracklets s..e-1: first and second detection, time gap, chord, observer baseline."""
        return self._device_batch(*self._host_batch(s, e))

    def _host_batch(self, s, e):
        """Tracklets s..e-1 as two contiguous host index arrays (memory-mapped read; runs in a helper thread)."""
        q = self._p(slice(s, e))
        return np.ascontiguousarray(q[:, 0]), np.ascontiguousarray(q[:, 1])

    def _device_batch(self, qi, qj):
        """Device pair arrays of one batch from host index arrays (see `_pair_batch`)."""
        xp = self.xp
        pi, pj = xp.asarray(qi), xp.asarray(qj)
        pdt = self.t[pj] - self.t[pi]
        chord = xp.sqrt(xp.sum((self.u[pj] - self.u[pi])**2, axis=1))
        base = xp.sqrt(xp.sum((self.o[pj] - self.o[pi])**2, axis=1))
        return pi, pj, pdt, chord, base

    def _use_rate_index(self):
        if self._dev is not None or self.nbatches <= 1:
            return False
        ri = self.rate_index
        if ri in (True, 'on'):
            return True
        if ri in (False, 'off', None):
            return False
        if not self.B.gpu:
            return False
        try:
            avail = os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        except (ValueError, OSError, AttributeError):
            return False
        return 12*len(self.p_host) < 0.25*avail

    def _build_rate_index(self):
        """Sort the tracklets of every batch by their sky rate chord/dt, once.

        Keeps, per batch, the tracklets' detection indices and their position in the batch in rate order (int32,
        12 bytes per tracklet, while detections and batch size stay below 2**31; any number of tracklets), and per block of `RATE_BLOCK` consecutive sorted tracklets the smallest rate
        (rounded down) and the largest observer-baseline rate base/dt (rounded up). The speed pre-selection
        `chord*rho_min <= vesc*dt + base` cannot pass any tracklet of a block with
        `rate_min*rho_min > vesc + base_max`, so such blocks are skipped without changing the selection.
        """
        t0 = time.time()
        xp = self.xp
        idx = []
        n = len(self.p_host)
        # detection indices and positions inside one batch: int32 while they fit (the window's tracklet count,
        # which can exceed 2**31 on DP2-size windows, does not matter: batch offsets are added in int64)
        dti = _index_dtype(len(self.night))
        dtp = _index_dtype(max(int(self.batch), 1))
        for s, (pi, pj, pdt, chord, base) in self._batches(plain=True):
            pos = xp.arange(len(pi), dtype=np.int64)
            safe = pdt > 0
            key = xp.where(safe, chord/xp.where(safe, pdt, 1.0), 0.0)
            brt = xp.where(safe, base/xp.where(safe, pdt, 1.0), np.inf)
            order = xp.argsort(key)
            k = self.B.host(key[order]).astype(np.float64)
            b = self.B.host(brt[order]).astype(np.float64)
            qi = self.B.host(pi[order]).astype(dti)
            qj = self.B.host(pj[order]).astype(dti)
            po = self.B.host(pos[order]).astype(dtp)
            starts = np.arange(0, len(k), RATE_BLOCK)
            kmin = _round_down32(k[starts])
            bmax = _round_up32(np.maximum.reduceat(b, starts)) if len(k) else np.zeros(0, np.float32)
            idx.append((s, qi, qj, po, starts, kmin, bmax))
        self._ri = idx
        self.stats['t_rate_index'] += time.time() - t0
        if self.profile:
            import sys
            print(f'[profile] rate index of {n:,} tracklets in {len(idx)} batches built in '
                  f'{self.stats["t_rate_index"]:.1f}s', file=sys.stderr, flush=True)

    def _indexed_host_batches(self, cut):
        """Host batches (qi, qj, positions) of the tracklets in rate-index blocks that `cut` can pass. Batches
        follow the stored order and hold at most `self.batch` tracklets; inside a batch the tracklets are in
        rate order (the device puts them back in stored order, see `_batches`)."""
        acc, nacc = [], 0
        for s, qi, qj, po, starts, kmin, bmax in self._ri:
            ok = np.zeros(len(starts), bool)
            for rho_min, vesc in cut.values():
                ok |= kmin.astype(np.float64)*rho_min <= vesc + bmax.astype(np.float64)
            if not ok.any():
                continue
            ends = np.r_[starts[1:], len(qi)]
            sl = [slice(starts[k], ends[k]) for k in np.flatnonzero(ok)]
            part = (np.concatenate([qi[x] for x in sl]), np.concatenate([qj[x] for x in sl]),
                    np.concatenate([po[x] for x in sl]).astype(np.int64) + s)
            if acc and nacc + len(part[0]) > self.batch:
                yield tuple(np.concatenate([a[c] for a in acc]) for c in range(3))
                acc, nacc = [], 0
            acc.append(part); nacc += len(part[0])
        if acc:
            yield tuple(np.concatenate([a[c] for a in acc]) for c in range(3))

    def _batches(self, cut=None, plain=False):
        """Device pair arrays of every batch, as (positions, arrays): positions is the stored index of the
        first tracklet (an int, consecutive tracklets) or an array of stored indices (rate index). With several
        batches the host side of the next batch runs in a helper thread while the device works on the current
        one. With `cut` ({root: (rho_min, vesc)}) and a rate index, only blocks that can pass are streamed."""
        if self._dev is not None:
            yield 0, self._dev
            return
        from concurrent.futures import ThreadPoolExecutor
        n = len(self.p_host)
        if cut is not None and not plain and self._use_rate_index():
            if self._ri is None:
                self._build_rate_index()
            it = self._indexed_host_batches(cut)
            nxt = lambda: next(it, None)
            with ThreadPoolExecutor(1) as ex:
                fut = ex.submit(nxt)
                while True:
                    t0 = time.time()
                    hb = fut.result()
                    self.stats['t_wait_host'] += time.time() - t0
                    if hb is None:
                        return
                    fut = ex.submit(nxt)
                    qi, qj, pos = hb
                    self.stats['streamed'] += len(pos)
                    xp = self.xp
                    pos = xp.asarray(pos)
                    o = xp.argsort(pos)                  # back to the stored order, as without the index
                    pos = pos[o]
                    qi = xp.asarray(qi.astype(np.int64))[o]
                    qj = xp.asarray(qj.astype(np.int64))[o]
                    yield pos, self._device_batch(qi, qj)
            return
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(self._host_batch, 0, min(self.batch, n))
            for b in range(self.nbatches):
                s = b*self.batch
                t0 = time.time()
                qi, qj = fut.result()
                self.stats['t_wait_host'] += time.time() - t0
                if b + 1 < self.nbatches:
                    fut = ex.submit(self._host_batch, s + self.batch, min(s + 2*self.batch, n))
                if not plain:
                    self.stats['streamed'] += len(qi)
                yield s, self._device_batch(qi, qj)

    def _arrows(self, r0, rdot0, root):
        """Admissible arrows of one hypothesis and root, propagated to tref, over all tracklet batches."""
        return self._arrows_roots(r0, rdot0, (root,))[root]

    def _arrows_roots(self, r0, rdot0, roots):
        """Admissible arrows of one hypothesis for each of `roots` ({root: (sel, X3, V3, rho) or None}), in one
        pass over the tracklet batches, so that every batch is read and sent to the device once per hypothesis,
        not once per root. Same arrows, in the same order, as one pass per root."""
        xp = self.xp
        u, o, t, tref = self.u, self.o, self.t, self.tref
        GMr = (GM*r0)**0.5                                          # circular angular momentum
        # radial state of the hypothesis at every detection time, once (circular h)
        rr, rd = ge.radial_solve(xp, r0, rdot0, GMr, t - tref, self.radial, self.rk4_steps)
        out = {root: None for root in roots}
        cut = {}
        for root in roots:
            rho = ge.sphere_intercept(xp, u, o, rr, root)
            if not bool(xp.isfinite(rho).any()):
                continue
            # exact, hypothesis-specific superset cut on the one-time tracklets (pair-once banding)
            rho_min = max(0.9*float(xp.nanmin(rho)), self.rho_min); r_min = 0.9*float(xp.nanmin(rr))
            cut[root] = (rho_min, (2*GM/max(r_min, 0.05) + self.vinf2)**0.5)
        if not cut:
            return out
        parts = {root: [] for root in cut}
        t0 = time.time()
        # several batches on a GPU: arrows stay on the device while they take less than a quarter of the memory
        # that was free when the hypothesis started, then all of them move to host memory
        spill = self._dev is None and self.B.gpu
        budget, held = 0.0, 0
        if spill:
            try:
                budget = 0.25*float(self.B.free_bytes())
            except Exception:
                budget = 0.0
        on_host = False
        for s, (pi, pj, pdt, chord, base) in self._batches(cut):
            for root, (rho_min, vesc) in cut.items():
                sel = xp.nonzero(chord*rho_min <= vesc*pdt + base)[0]
                self.stats['arrows_eval'] += int(sel.size)
                if sel.size == 0:
                    continue
                a = self._arrow_batch(pi[sel], pj[sel], rr, rd, r0, rdot0, GMr, root)
                if a is not None:
                    k, xpp, vpp, rk = a
                    idx = sel[k] + s if isinstance(s, int) else s[sel[k]]
                    parts[root].append((idx, xpp, vpp, rk))
                    if spill:
                        held += int(idx.size)*ARROW_PART_BYTES
                        if not on_host and held > budget:
                            for ps in parts.values():
                                ps[:] = [tuple(self.B.host(q) for q in pt) for pt in ps]
                            on_host = True
                        elif on_host:
                            parts[root][-1] = tuple(self.B.host(q) for q in parts[root][-1])
        self.stats['t_batches'] += time.time() - t0
        for root, ps in parts.items():
            n = sum(int(q[0].size) for q in ps)
            self.stats['arrows_adm'] += n
            if n < self.min_samples:
                continue
            if len(ps) == 1:
                out[root] = ps[0]
                continue
            cat = np.concatenate if isinstance(ps[0][0], np.ndarray) else xp.concatenate
            out[root] = tuple(cat([q[c] for q in ps]) for c in range(4))
        return out

    def _arrow_batch(self, i, j, rr, rd, r0, rdot0, GMr, root):
        """Arrows of the tracklets (i, j): indices into the batch of the admissible ones, their state at tref and
        the topocentric range of the first detection."""
        xp = self.xp
        u, o, t, tref = self.u, self.o, self.t, self.tref
        ui, oi, ti, uj, oj, tj = u[i], o[i], t[i], u[j], o[j], t[j]
        lt = self.light_time
        # iteration 0: circular h, radial states taken from the per-detection solution
        h2 = GMr*GMr
        Pi, tei, rhoi = ge.project_from(xp, ui, oi, ti, rr[i], rd[i], ti, h2, root, lt)
        Pj, tej, rhoj = ge.project_from(xp, uj, oj, tj, rr[j], rd[j], tj, h2, root, lt)
        v = (Pj - Pi)/(tej - tei)[:, None]
        for it in range(self.sc_iter):
            # self-consistency: angular momentum implied by the arrow itself; one RK4 per arrow,
            # the tracklet's second detection follows by a short Taylor step from the first
            hn = xp.sqrt(xp.sum(xp.cross(Pi, v)**2, axis=1))
            h = xp.where(xp.isfinite(hn), hn, GMr)
            ra, rda = ge.radial_solve(xp, r0, rdot0, h, ti - tref, self.radial, self.rk4_steps)
            h2 = h*h
            Pi, tei, rhoi = ge.project_from(xp, ui, oi, ti, ra, rda, ti, h2, root, lt)
            Pj, tej, rhoj = ge.project_from(xp, uj, oj, tj, ra, rda, ti, h2, root, lt)
            v = (Pj - Pi)/(tej - tei)[:, None]
        rP = xp.sqrt(xp.sum(Pi*Pi, axis=1))
        ok = xp.isfinite(rP) & xp.isfinite(v).all(axis=1)
        ok &= xp.sum(v*v, axis=1) < 2*GM/xp.where(ok, rP, 1.0) + self.vinf2   # admissible: bound (+ vinf_max)
        if self.rho_min > 0:                                    # both detections at least rho_min from the observer
            ok &= (rhoi >= self.rho_min) & (rhoj >= self.rho_min)
        k = xp.nonzero(ok)[0]
        if k.size == 0:
            return None
        xpp, vpp, okp = propagate(xp, Pi[k], v[k], tref - tei[k], return_ok=True)
        if not bool(okp.all()):                                 # non-converged propagation (NaN): drop
            g = xp.nonzero(okp)[0]
            k, xpp, vpp = k[g], xpp[g], vpp[g]
        if k.size == 0:
            return None
        return k, xpp, vpp, rhoi[k]

    def _conflicted(self, lab_h, sel_h):
        """Cluster labels that hold two different detections taken in the same exposure."""
        m = lab_h >= 0
        if not m.any():
            return np.zeros(0, np.int64)
        L = np.repeat(lab_h[m], 2); det = self._p(sel_h[m]).ravel()
        ld = np.unique(np.stack([L, det], 1), axis=0)
        le = np.unique(np.stack([ld[:, 0], self.expo[ld[:, 1]]], 1), axis=0)
        nd = np.bincount(ld[:, 0]); ne = np.bincount(le[:, 0], minlength=len(nd))
        return np.flatnonzero(ne < nd)

    def _split(self, X6, lab, sel, eps):
        """Re-cluster impossible clusters (two detections of one exposure) with half the radius, recursively.
        A large radius chains neighbouring objects into one cluster that then fails the orbit fit; splitting
        recovers them. All conflicted clusters of one level are re-clustered together in a single grouped
        DBSCAN pass (a Python loop over them made hundreds of tiny GPU launches per cluster)."""
        xp = self.xp
        lab_h = self.B.host(lab).copy(); sel_h = self.B.host(sel)
        nxt = int(lab_h.max()) + 1 if lab_h.size else 0
        bad = self._conflicted(lab_h, sel_h)
        e = eps
        for _ in range(self.split_levels):
            if bad.size == 0:
                break
            e = e/2
            isbad = np.zeros(nxt, bool); isbad[bad] = True
            idx = np.flatnonzero(isbad[np.where(lab_h >= 0, lab_h, 0)] & (lab_h >= 0))
            grp = np.unique(lab_h[idx], return_inverse=True)[1].ravel()
            sub = self.B.host(dbscan(self.B, X6[xp.asarray(idx)], e, self.min_samples, groups=xp.asarray(grp),
                                     max_pairs=self._max_pairs()))
            lab_h[idx] = np.where(sub >= 0, sub + nxt, -1)
            self.stats['splits'] += int(bad.size)
            k = int(sub.max()) + 1 if sub.size else 0
            bad = self._conflicted(np.where(sub >= 0, sub, -1), sel_h[idx]) + nxt if k else np.zeros(0, np.int64)
            nxt += k
        # relabel 0..k-1
        used = lab_h >= 0
        if used.any():
            _, inv = np.unique(lab_h[used], return_inverse=True)
            lab_h[used] = inv
        return xp.asarray(lab_h)

    def link_hypothesis(self, r0, rdot0):
        """Candidate linkages of one hypothesis (both roots).

        On the GPU, the arrows are clustered in one piece when they fit in half of the free device memory
        (`BYTES_PER_ARROW` each). Otherwise they are cut into slabs along the coordinate of largest spread of their
        positions at tref, each slab extended by 10 clustering radii on both sides so that a cluster lies whole in
        at least one slab, and the slabs are clustered one after another; a slab that still runs out of memory is
        cut in two again. Duplicates from the overlaps are removed by `merge`. Counted in `stats['tiles']`.

        Returns:
            list of tuples (detection indices, mean state, position spread, velocity spread, r0, rdot0,
            root, scale-free tightness). Pass lists from several hypotheses or processes to `merge`.
        """
        xp = self.xp
        out = []
        t0, w0, b0 = time.time(), self.stats['t_wait_host'], self.stats['t_batches']
        s0 = self.stats['streamed']; h0 = self.stats['hot_arrows']
        # several batches: one pass over them for both roots (each batch read and sent once); arrows are on the host
        # then. One batch stays on the device anyway: one root at a time keeps less device memory in use.
        multi = self._dev is None and self.nbatches > 1
        arrows = self._arrows_roots(r0, rdot0, self.roots) if multi else {}
        for root in self.roots:
            a = arrows.pop(root) if multi else self._arrows(r0, rdot0, root)
            if a is None:
                continue
            sel, X3, V3, rho = a
            # rho-scaled clustering radius: cr * min(1, median topocentric range of this hypothesis' arrows), or
            # cr * median range with rho_scaled_radius='range' (distant objects)
            med = float(np.median(rho)) if isinstance(rho, np.ndarray) else float(xp.median(rho))
            eps = self.cr*_radius_scale(self.rho_scaled, med)
            cap = self._arrow_capacity()
            if cap is None or len(sel) <= cap:
                try:
                    out.extend(self._cluster(*(xp.asarray(q) for q in (sel, X3, V3)), eps, r0, rdot0, root))
                    continue
                except MemoryError:
                    self._free_device()
                    cap = max(self.min_samples, len(sel)//2)
            h = tuple(self.B.host(q) for q in (sel, X3, V3))
            del sel, X3, V3, rho, a
            self._free_device()
            out.extend(self._cluster_tiled(*h, eps, r0, rdot0, root, cap, 0))
        if self.profile:
            import sys
            tb = self.stats['t_batches'] - b0
            st = self.stats['streamed'] - s0
            print(f'[profile] r={r0:.4g} rdot={rdot0:+.4g}: {time.time() - t0:.1f}s total, {tb:.1f}s in '
                  f'{self.nbatches} tracklet batches (of which {self.stats["t_wait_host"] - w0:.1f}s waiting for '
                  f'host reads), {time.time() - t0 - tb:.1f}s clustering; {len(out)} clusters; streamed '
                  f'{st:,} of {len(self.p_host):,} tracklets'
                  + (' (rate index)' if self._ri is not None else '')
                  + (f'; {self.stats["hot_arrows"] - h0:,} arrows dropped in dense piles'
                     if self.stats['hot_arrows'] > h0 else ''), file=sys.stderr,
                  flush=True)
        return out

    def _free_device(self):
        if self.B.gpu:
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    def _arrow_capacity(self):
        """Arrows clustered at once: `max_arrows`, or half of the free GPU memory; None (no limit) on the CPU."""
        if self.max_arrows is not None:
            return self.max_arrows
        if not self.B.gpu:
            return None
        self._free_device()
        try:
            return max(1000, int(0.5*self.B.free_bytes()/BYTES_PER_ARROW))
        except Exception:
            return None

    def _max_pairs(self):
        """Neighbour pairs one DBSCAN pass may hold: a quarter of the free GPU memory at about 48 bytes per pair
        (pair indices, degrees, core masks, components); 100 million on the CPU."""
        if self.max_pairs is not None:
            return self.max_pairs
        if not self.B.gpu:
            return 100_000_000
        try:
            return max(30_000_000, int(0.25*self.B.free_bytes()/48))
        except Exception:
            return 30_000_000

    def _cluster_tiled(self, sel, X3, V3, eps, r0, rdot0, root, cap, depth):
        """Cluster host arrows in overlapping slabs of at most about `cap` arrows each.

        A slab that holds most of its parent's arrows (a dense pile narrower than the slab overlap) cannot be cut
        further; cutting it again would redo nearly all the work at every level. Such a set is clustered once, and
        if its neighbour pairs still do not fit, arrows in hot cells (`cluster.hot_cells`: more than 1000, then
        300, then 100 arrows in one cell of the clustering radius) are dropped first; the number dropped is
        counted in `stats['hot_arrows']`."""
        xp = self.xp
        n = len(sel)
        if n <= cap or depth > 12:   # fits, or no further cutting
            try:
                return self._cluster(xp.asarray(sel), xp.asarray(X3), xp.asarray(V3), eps, r0, rdot0, root)
            except MemoryError:
                self._free_device()
                if depth > 12 or n < 2*self.min_samples:
                    return self._cluster_pruned(sel, X3, V3, eps, r0, rdot0, root)
                cap = n//2
        ax = int(np.argmax(X3.max(axis=0) - X3.min(axis=0)))
        x = X3[:, ax]
        order = np.argsort(x, kind='stable')
        k = -(-n//cap)
        cuts = x[order[np.linspace(0, n - 1, k + 1).astype(np.int64)]]
        halo = 10*eps
        slabs = []
        for i in range(k):
            lo, hi = cuts[i] - halo, cuts[i + 1] + halo
            m = np.flatnonzero((x >= lo) & (x <= hi))
            if len(m) >= self.min_samples:
                slabs.append(m)
        if any(len(m) > 0.75*n for m in slabs):     # the cut does not shrink the set: no further cutting
            return self._cluster_pruned(sel, X3, V3, eps, r0, rdot0, root)
        out = []
        for m in slabs:
            self.stats['tiles'] += 1
            out.extend(self._cluster_tiled(sel[m], X3[m], V3[m], eps, r0, rdot0, root, cap, depth + 1))
        return out

    def _cluster_pruned(self, sel, X3, V3, eps, r0, rdot0, root):
        """Cluster a set that cannot be cut into slabs: as a whole, else without the arrows of hot cells."""
        from .cluster import hot_cells
        xp = self.xp
        for limit in (None, 1000, 300, 100):
            if limit is None:
                keep = np.arange(len(sel))
            else:
                X6 = np.concatenate([np.asarray(X3), np.asarray(V3)*self.tscale], axis=1)
                hot = self.B.host(hot_cells(xp, xp.asarray(X6), eps, limit))
                keep = np.flatnonzero(~hot)
                if len(keep) == len(sel):
                    continue
            try:
                out = self._cluster(xp.asarray(sel[keep]), xp.asarray(X3[keep]), xp.asarray(V3[keep]), eps, r0,
                                    rdot0, root)
            except MemoryError:
                self._free_device()
                continue
            dropped = len(sel) - len(keep)
            if dropped:
                self.stats['hot_arrows'] += dropped
                import sys
                print(f'dense pile at r={r0:.4g} rdot={rdot0:+.4g}: dropped {dropped:,} of {len(sel):,} arrows in '
                      f'cells with more than {limit} arrows', file=sys.stderr, flush=True)
            return out
        self.stats['skipped'] += 1
        return []

    def _cluster(self, sel, X3, V3, eps, r0, rdot0, root):
        """Clusters of one set of arrows (device arrays) -> candidate tuples."""
        xp = self.xp
        out = []
        X6 = xp.concatenate([X3, V3*self.tscale], axis=1)
        lab = dbscan(self.B, X6, eps, self.min_samples, max_pairs=self._max_pairs())
        if self.split_levels:
            lab = self._split(X6, lab, sel, eps)
        m = xp.nonzero(lab >= 0)[0]
        if m.size == 0:
            return out
        lab_m = lab[m]; ncl = int(lab_m.max()) + 1
        S = xp.concatenate([X3[m], V3[m]], axis=1)
        mean, var, cnt = trimmed_mean_var(xp, S, lab_m, ncl, self.trim)
        var_pos = xp.sqrt(xp.sum(var[:, :3]**2, axis=1)); var_vel = xp.sqrt(xp.sum(var[:, 3:]**2, axis=1))
        # membership on host (small): observations per cluster, night count
        lab_h = self.B.host(lab_m); sel_h = self.B.host(sel[m])
        pij = self._p(sel_h)
        mean_h, vp_h, vv_h = self.B.host(mean), self.B.host(var_pos), self.B.host(var_vel)
        # unique detections and distinct nights of every cluster with array operations: a Python loop over
        # clusters (thousands per hypothesis on dense data) cost more than the GPU work itself
        nd, nspan = len(self.night), self.night_span
        key = np.unique(np.repeat(lab_h, 2)*nd + pij.ravel())     # (cluster, detection), sorted
        kl, kd = key//nd, key % nd
        nn = np.bincount(np.unique(kl*nspan + self.night0[kd])//nspan, minlength=ncl)
        ok = nn >= self.min_nights
        if self.var_limit is not None:
            ok &= ~(vp_h > self.var_limit)
        keep = ok[kl]
        kl, kd = kl[keep], kd[keep]
        if kl.size == 0:
            return out
        cuts = np.flatnonzero(np.diff(kl)) + 1
        for L, ids in zip(kl[np.r_[0, cuts]].tolist(), np.split(kd, cuts)):
            out.append((ids, mean_h[L], vp_h[L], vv_h[L], r0, rdot0, root, vp_h[L]/eps**2))
        return out

    def run(self, hypotheses, chi2_iters=100, verbose=False, progress=None, progress_interval=30.0):
        """Link all hypotheses, merge duplicates and rank the candidates.

        Args:
            hypotheses: iterable of (r [au], rdot [au/day]) at `tref`, e.g. from `hypothesis_grid`.
            chi2_iters: Levenberg-Marquardt iterations of the final fit.
            verbose: print progress every 20 hypotheses.
            progress: progress display with ETA on stderr: 'auto', 'bar', 'log' or None/'off' (see `progress.Progress`).
            progress_interval: seconds between lines in 'log' mode.

        Returns:
            DataFrame sorted by `chi2_red`, one row per candidate linkage (see the Output page).
        """
        with np.errstate(all='ignore'):
            return self._run(hypotheses, chi2_iters, verbose, progress, progress_interval)

    def _run(self, hypotheses, chi2_iters=100, verbose=False, progress=None, progress_interval=30.0):
        t0 = time.time()
        best = {}
        hypotheses = list(hypotheses)
        bar = Progress(len(hypotheses), 'hypotheses', progress, interval=progress_interval, unit='hypotheses')
        for n, (r0, rd0) in enumerate(hypotheses):
            for c in self.link_hypothesis(float(r0), float(rd0)):
                key = c[0].tobytes()
                if key not in best or c[7] < best[key][7]:   # scale-free tightness, see merge()
                    best[key] = c
            bar.update(n + 1, f'{len(best)} candidates')
            if verbose and n % 20 == 0:
                bar.write(f'hypothesis {n}/{len(hypotheses)}  candidates {len(best)}  {time.time()-t0:.0f}s')
        bar.close()
        self.stats['t_hyp'] = time.time() - t0
        return self.finalize(list(best.values()), chi2_iters, progress=progress, progress_interval=progress_interval)

    @staticmethod
    def merge(candidate_lists):
        """Deduplicate identical observation sets across hypotheses.

        The copy kept is the one with the smallest position spread relative to its own clustering radius
        squared. Comparing raw spreads would favour hypotheses with small topocentric ranges, whose arrows
        always crowd together, and their mean states are poor starting points for the fit.
        """
        best = {}
        for lst in candidate_lists:
            for c in lst:
                key = c[0].tobytes()
                if key not in best or c[7] < best[key][7]:
                    best[key] = c
        return list(best.values())

    def finalize(self, cl, chi2_iters=100, progress=None, progress_interval=30.0, callback=None):
        """Batched chi^2 refinement and ranking of merged candidates.

        Args:
            cl: candidates from `merge` (or concatenated `link_hypothesis` output).
            chi2_iters: Levenberg-Marquardt iterations.
            progress: progress display of the fit on stderr: 'auto', 'bar', 'log' or None/'off'.
            progress_interval: seconds between lines in 'log' mode.
            callback: alternatively a function(iteration, iters, n_active) called after every fit iteration.

        Returns:
            DataFrame sorted by `chi2_red`.
        """
        with np.errstate(all='ignore'):
            if not cl:
                return pd.DataFrame()
            if callback is None and resolve_mode(progress) != 'off':
                with Progress(chi2_iters, f'chi2 fit ({len(cl)} candidates)', progress, interval=progress_interval,
                              unit='iterations') as bar:
                    return self._finalize(cl, chi2_iters, lambda i, n, a: bar.update(i, f'{a} still improving'))
            return self._finalize(cl, chi2_iters, callback)

    def _finalize(self, cl, chi2_iters, callback=None):
        if not cl:
            return pd.DataFrame()
        t1 = time.time()
        xp = self.xp
        ci = np.concatenate([np.full(len(c[0]), k) for k, c in enumerate(cl)])
        mem = np.concatenate([c[0] for c in cl])
        S0 = xp.asarray(np.array([c[1] for c in cl]))
        mi = xp.asarray(mem)
        S, chi, dof = chi2mod.refine(xp, S0, xp.asarray(ci), self.u[mi], self.t[mi], self.o[mi], self.sig[mi], self.tref, iters=chi2_iters,
                                     callback=callback)
        S, chi, dof = self.B.host(S), self.B.host(chi), self.B.host(dof)
        self.stats['t_chi2'] = time.time() - t1
        df = pd.DataFrame(dict(obsIds=[self.obsId[c[0]] for c in cl], n_obs=[len(c[0]) for c in cl],
                               n_nights=[len(np.unique(self.night[c[0]])) for c in cl],
                               r=[c[4] for c in cl], rdot=[c[5] for c in cl], root=[c[6] for c in cl],
                               var_pos=[c[2] for c in cl], var_vel=[c[3] for c in cl],
                               chi2=chi, dof=dof))
        df['chi2_red'] = df.chi2/np.maximum(df.dof, 1)
        df[['x', 'y', 'z', 'vx', 'vy', 'vz']] = S
        df['epoch'] = self.tref
        return df.sort_values('chi2_red').reset_index(drop=True)


def hypothesis_grid(r_min=0.8, r_max=4.0, n_r=20, rdot_max=0.02, n_rdot=9):
    """Hypothesis grid: `n_r` log-spaced r in [r_min, r_max] times `n_rdot` uniform rdot in [-rdot_max, rdot_max].

    Returns:
        list of (r [au], rdot [au/day]) tuples.
    """
    return [(r, rd) for r in np.geomspace(r_min, r_max, n_r) for rd in np.linspace(-rdot_max, rdot_max, n_rdot)]
