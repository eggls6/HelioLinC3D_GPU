"""HelioLinC (r, rdot) linker with pair-once tracklets, both sphere roots, light-time, self-consistent
radial motion, admissible-region pruning, rho-scaled clustering, mean-state filtering and chi^2 ranking.
All per-hypothesis work runs on the array backend (CuPy on GPU, NumPy otherwise)."""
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
        rho_scaled_radius: scale `cr` by min(1, median topocentric range) of each hypothesis.
        light_time: iterate the emission time of every detection.
        sc_iter: self-consistency iterations of each arrow's angular momentum in r(t).
        roots: sphere-intercept roots to test: +1 far, -1 near (both matter only for r < observer distance).
        mean_state_var_limit: drop clusters whose position spread (au^2) exceeds this. None keeps all.
        trim: fraction trimmed from each tail for the cluster mean state.
        tracklet_kw: extra keyword arguments for `make_tracklets`.
        cross_station: also pair detections of different stations within a night.
        max_baseline: largest station separation [au] for cross-station pairs.
        tref: reference epoch [MJD]. Default: middle of the window.
    """

    def __init__(self, detections, backend=None, cr=0.002, min_samples=3, min_nights=3, tscale=None,
                 rho_scaled_radius=True, light_time=True, sc_iter=2, roots=(1, -1),
                 mean_state_var_limit=None, trim=0.25, tracklet_kw=None, cross_station=False,
                 max_baseline=0.0, tref=None):
        self.B = backend or Backend()
        xp = self.xp = self.B.xp
        d = detections.reset_index(drop=True)
        self.obsId = d.obsId.values
        self.night = d.night.values.astype(np.int64)
        st = d.station.values.astype(np.int64) if 'station' in d else np.zeros(len(d), np.int64)
        sig = d.sigma_arcsec.values if 'sigma_arcsec' in d else np.full(len(d), 0.1)
        u = ge.radec_to_ecliptic_unit(np, d.RA.values, d.DEC.values)
        o = d[['x_obs', 'y_obs', 'z_obs']].values.astype(float)
        t = d.time.values.astype(float)
        self.tref = 0.5*(t.min() + t.max()) if tref is None else tref
        self.tscale = (t.max() - t.min())/4 if tscale is None else tscale
        self.cr, self.min_samples, self.min_nights = cr, min_samples, min_nights
        self.rho_scaled, self.light_time, self.sc_iter, self.roots = rho_scaled_radius, light_time, sc_iter, roots
        self.var_limit, self.trim = mean_state_var_limit, trim
        t0 = time.time()
        p = make_tracklets(u, t, self.night, st, o, cross_station=cross_station, max_baseline=max_baseline, **(tracklet_kw or {}))
        self.t_tracklets = time.time() - t0
        self.ntracklets = len(p)
        # device arrays
        self.u, self.o, self.t = xp.asarray(u), xp.asarray(o), xp.asarray(t)
        self.sig = xp.asarray(np.radians(sig/3600))
        self.pi, self.pj = xp.asarray(p[:, 0]), xp.asarray(p[:, 1])
        self.pdt = self.t[self.pj] - self.t[self.pi]
        self.chord = xp.sqrt(xp.sum((self.u[self.pj] - self.u[self.pi])**2, axis=1))
        self.base = xp.sqrt(xp.sum((self.o[self.pj] - self.o[self.pi])**2, axis=1))
        self.p_host = p
        self.stats = dict(arrows_eval=0, arrows_adm=0, t_hyp=0.0)

    # ---------------------------------------------------------------------------------------------
    def _arrows(self, r0, rdot0, root):
        xp = self.xp
        u, o, t, tref = self.u, self.o, self.t, self.tref
        GMr = (GM*r0)**0.5                                          # circular angular momentum
        # radial state of the hypothesis at every detection time, once (circular h)
        rr, rd = ge.radial_state(xp, r0, rdot0, GMr, t - tref)
        rho = ge.sphere_intercept(xp, u, o, rr, root)
        if not bool(xp.isfinite(rho).any()):
            return None
        # exact, hypothesis-specific superset cut on the one-time tracklets (pair-once banding)
        rho_min = 0.9*float(xp.nanmin(rho)); r_min = 0.9*float(xp.nanmin(rr))
        vesc = (2*GM/max(r_min, 0.05))**0.5
        sel = xp.nonzero(self.chord*rho_min <= vesc*self.pdt + self.base)[0]
        self.stats['arrows_eval'] += int(sel.size)
        if sel.size < self.min_samples:
            return None
        i, j = self.pi[sel], self.pj[sel]
        ui, oi, ti, uj, oj, tj = u[i], o[i], t[i], u[j], o[j], t[j]
        lt = self.light_time
        # iteration 0: circular h, radial states taken from the per-detection solution
        h2 = GMr*GMr
        Pi, tei, rhoi = ge.project_from(xp, ui, oi, ti, rr[i], rd[i], ti, h2, root, lt)
        Pj, tej, _ = ge.project_from(xp, uj, oj, tj, rr[j], rd[j], tj, h2, root, lt)
        v = (Pj - Pi)/(tej - tei)[:, None]
        for it in range(self.sc_iter):
            # self-consistency: angular momentum implied by the arrow itself; one RK4 per arrow,
            # the tracklet's second detection follows by a short Taylor step from the first
            hn = xp.sqrt(xp.sum(xp.cross(Pi, v)**2, axis=1))
            h = xp.where(xp.isfinite(hn), hn, GMr)
            ra, rda = ge.radial_state(xp, r0, rdot0, h, ti - tref)
            h2 = h*h
            Pi, tei, rhoi = ge.project_from(xp, ui, oi, ti, ra, rda, ti, h2, root, lt)
            Pj, tej, _ = ge.project_from(xp, uj, oj, tj, ra, rda, ti, h2, root, lt)
            v = (Pj - Pi)/(tej - tei)[:, None]
        rP = xp.sqrt(xp.sum(Pi*Pi, axis=1))
        ok = xp.isfinite(rP) & xp.isfinite(v).all(axis=1)
        ok &= xp.sum(v*v, axis=1) < 2*GM/xp.where(ok, rP, 1.0)        # admissible: heliocentric bound
        k = xp.nonzero(ok)[0]
        self.stats['arrows_adm'] += int(k.size)
        if k.size < self.min_samples:
            return None
        xpp, vpp = propagate(xp, Pi[k], v[k], tref - tei[k])
        return sel[k], xpp, vpp, rhoi[k]

    def link_hypothesis(self, r0, rdot0):
        """Candidate linkages of one hypothesis (both roots).

        Returns:
            list of tuples (detection indices, mean state, position spread, velocity spread, r0, rdot0,
            root, scale-free tightness). Pass lists from several hypotheses or processes to `merge`.
        """
        xp = self.xp
        out = []
        for root in self.roots:
            a = self._arrows(r0, rdot0, root)
            if a is None:
                continue
            sel, X3, V3, rho = a
            # rho-scaled clustering radius: cr * min(1, median topocentric range of this hypothesis' arrows)
            X6 = xp.concatenate([X3, V3*self.tscale], axis=1)
            eps = self.cr*(min(1.0, float(xp.median(rho))) if self.rho_scaled else 1.0)
            try:
                lab = dbscan(self.B, X6, eps, self.min_samples)
            except MemoryError:
                self.stats['skipped'] = self.stats.get('skipped', 0) + 1
                continue
            m = xp.nonzero(lab >= 0)[0]
            if m.size == 0:
                continue
            lab_m = lab[m]; ncl = int(lab_m.max()) + 1
            S = xp.concatenate([X3[m], V3[m]], axis=1)
            mean, var, cnt = trimmed_mean_var(xp, S, lab_m, ncl, self.trim)
            var_pos = xp.sqrt(xp.sum(var[:, :3]**2, axis=1)); var_vel = xp.sqrt(xp.sum(var[:, 3:]**2, axis=1))
            # membership on host (small): observations per cluster, night count
            lab_h = self.B.host(lab_m); sel_h = self.B.host(sel[m])
            pij = self.p_host[sel_h]
            mean_h, vp_h, vv_h = self.B.host(mean), self.B.host(var_pos), self.B.host(var_vel)
            order = np.argsort(lab_h, kind='stable')
            cuts = np.flatnonzero(np.diff(lab_h[order])) + 1
            for grp in np.split(order, cuts):
                L = lab_h[grp[0]]
                if self.var_limit is not None and vp_h[L] > self.var_limit:
                    continue
                ids = np.unique(pij[grp].ravel())
                if len(np.unique(self.night[ids])) < self.min_nights:
                    continue
                out.append((ids, mean_h[L], vp_h[L], vv_h[L], r0, rdot0, root, vp_h[L]/eps**2))
        return out

    def run(self, hypotheses, chi2_iters=100, verbose=False):
        """Link all hypotheses, merge duplicates and rank the candidates.

        Args:
            hypotheses: iterable of (r [au], rdot [au/day]) at `tref`, e.g. from `hypothesis_grid`.
            chi2_iters: Levenberg-Marquardt iterations of the final fit.
            verbose: print progress every 20 hypotheses.

        Returns:
            DataFrame sorted by `chi2_red`, one row per candidate linkage (see the Output page).
        """
        with np.errstate(all='ignore'):
            return self._run(hypotheses, chi2_iters, verbose)

    def _run(self, hypotheses, chi2_iters=100, verbose=False):
        t0 = time.time()
        best = {}
        for n, (r0, rd0) in enumerate(hypotheses):
            for c in self.link_hypothesis(float(r0), float(rd0)):
                key = c[0].tobytes()
                if key not in best or c[7] < best[key][7]:   # scale-free tightness, see merge()
                    best[key] = c
            if verbose and n % 20 == 0:
                print(f'hypothesis {n}/{len(hypotheses)}  candidates {len(best)}  {time.time()-t0:.0f}s', flush=True)
        self.stats['t_hyp'] = time.time() - t0
        return self.finalize(list(best.values()), chi2_iters)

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

    def finalize(self, cl, chi2_iters=100):
        """Batched chi^2 refinement and ranking of merged candidates.

        Args:
            cl: candidates from `merge` (or concatenated `link_hypothesis` output).
            chi2_iters: Levenberg-Marquardt iterations.

        Returns:
            DataFrame sorted by `chi2_red`.
        """
        with np.errstate(all='ignore'):
            return self._finalize(cl, chi2_iters)

    def _finalize(self, cl, chi2_iters):
        if not cl:
            return pd.DataFrame()
        t1 = time.time()
        xp = self.xp
        ci = np.concatenate([np.full(len(c[0]), k) for k, c in enumerate(cl)])
        mem = np.concatenate([c[0] for c in cl])
        S0 = xp.asarray(np.array([c[1] for c in cl]))
        mi = xp.asarray(mem)
        S, chi, dof = chi2mod.refine(xp, S0, xp.asarray(ci), self.u[mi], self.t[mi], self.o[mi], self.sig[mi], self.tref, iters=chi2_iters)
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
