"""Command line interface: `heliolinc3d-gpu simulate | ppdb | link | motion | evaluate | difi | sarc | ades | submit | orbits`."""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from . import __version__
from .backend import Backend, parse_gpus
from .constants import KM_S
from .linker import HelioLinC, hypothesis_grid
from .synthetic import make_synthetic, evaluate
from . import purify
from .progress import Progress

# ------------------------------------------------------------------------------------------------- io

def read_table(path):
    """Read detections or results from .csv, .csv.gz, .pkl, or parquet (a file, or a directory dataset)."""
    from .ppdb import is_parquet
    if is_parquet(path):
        return pd.read_parquet(path)
    if path.endswith(('.pkl', '.pickle')):
        return pd.read_pickle(path)
    return pd.read_csv(path, low_memory=False)


def write_result(df, path):
    """Write a linking result. Id-list columns (`obsIds`, `submit_obsIds`, ...) become lists of strings in parquet
    and space-separated strings in CSV."""
    from .ppdb import PARQUET_EXT
    if path.endswith(('.pkl', '.pickle')):
        df.to_pickle(path)
        return
    d = df.copy()
    pq = path.endswith(PARQUET_EXT)
    for c in [c for c in d.columns if c.endswith('obsIds')]:
        d[c] = [list(map(str, o)) if pq else ' '.join(map(str, o)) for o in d[c]]
    if pq:
        d.to_parquet(path, index=False)
    else:
        d.to_csv(path, index=False)


def read_result(path, id_dtype=None):
    df = read_table(path)
    if len(df) and isinstance(df.obsIds.iloc[0], str):
        df['obsIds'] = [np.array(s.split(), dtype=id_dtype) for s in df.obsIds]
    elif len(df):
        df['obsIds'] = [np.asarray(o, dtype=id_dtype) for o in df.obsIds]
    return df

# --------------------------------------------------------------------------------------- link workers

_W = {}


def _init(shared_dir, kw, devq=None, use_gpu=False):
    """Pool worker: memory-mapped detections and rate-band tracklets (`rolling.share_arrays`) and linker options;
    with `devq`, one GPU taken from the queue."""
    from .rolling import load_shared
    if devq is not None:
        from .backend import use_device
        use_device(devq.get())
    from .tracklets import TrackletStore
    cols, _ = load_shared(shared_dir)
    bands = TrackletStore.open(shared_dir).bands
    det = pd.DataFrame({c: np.array(a) for c, a in cols.items()})
    _W.update(det=det, kw=kw, bands=bands, B=Backend(use_gpu), L=None, band=None)


def _work(job):
    """(band, hypotheses) -> candidate lists. A worker keeps the linker of its current band."""
    b, hyps = job
    if _W['band'] != b:
        _W['L'] = None
        _W['L'] = HelioLinC(_W['det'], backend=_W['B'], tracklets=_W['bands'][b], **_W['kw'])
        _W['band'] = b
    with np.errstate(all='ignore'):
        return [_W['L'].link_hypothesis(*h) for h in hyps]


def _linker_kwargs(a):
    kw = dict(cr=a.cr, min_samples=a.min_samples, min_nights=a.min_nights, light_time=not a.no_light_time,
              sc_iter=a.sc_iter, roots=tuple(a.roots), mean_state_var_limit=a.var_limit, trim=a.trim,
              rho_scaled_radius='off' if a.fixed_radius else a.cr_scale, cross_station=a.cross_station,
              max_baseline=a.max_baseline,
              tref=a.tref, tscale=a.tscale, split_levels=a.split_levels,
              batch_pairs='auto' if str(a.batch_pairs) == 'auto' else int(float(a.batch_pairs)),
              vinf_max=a.vinf_max*KM_S, rate_index={'on': True, 'off': False}.get(a.rate_index, 'auto'),
              radial=a.radial, rk4_steps='auto' if str(a.rk4_steps) == 'auto' else int(a.rk4_steps),
              rho_min=a.rho_min)
    if a.rho_min > 0:
        print(f'rho-min: arrows with a detection closer than {a.rho_min} au to the observer are dropped', flush=True)
    tk = {}
    if a.rate_range is not None:
        tk['ratemin_deg'], tk['ratemax_deg'] = a.rate_range
    for name in ('dtmin', 'dtmax', 'ratemax_deg', 'ratemin_deg', 'rho_floor'):
        v = getattr(a, name)
        if v is not None:
            tk[name] = v
    kw['tracklet_kw'] = tk or None
    return kw


def _chi2_cut(df, a):
    """Keep linkages below --chi2-max, and 3-night linkages below --chi2-max-3night."""
    if not len(df):
        return df
    keep = np.ones(len(df), bool)
    if a.chi2_max is not None and a.chi2_max >= 0:
        keep &= df.chi2_red.values < a.chi2_max
    if a.chi2_max_3night is not None and a.chi2_max_3night >= 0:
        keep &= (df.n_nights.values > 3) | (df.chi2_red.values < a.chi2_max_3night)
    return df[keep].reset_index(drop=True)


def _motion(df, det, a):
    """Add the apparent sky rate; drop linkages significantly slower than --min-motion (0.05"/h by default; 0 turns it off)."""
    from .motion import min_motion_cut
    if not len(df):
        return df
    df, n = min_motion_cut(df, det, a.min_motion, a.min_motion_nsigma)
    if a.min_motion:
        print(f'min motion: dropped {n} linkages slower than {a.min_motion:g}"/h '
              f'(by more than {a.min_motion_nsigma:g} sigma)', flush=True)
    return df


def _postprocess(df, det, mask, a, B):
    """chi2 cuts, re-attachment of thinned detections, optional minimum-motion cut, exclusive de-duplication."""
    df = _chi2_cut(df, a)
    if len(df) and not mask.all() and a.reattach_arcsec:
        df = purify.reattach(df, det, mask, a.reattach_arcsec, backend=B)
        df = _chi2_cut(df, a)
    df = _motion(df, det, a)
    if len(df) and not a.keep_overlaps:
        n = len(df)
        df = purify.exclusive(df)
        print(f'exclusive: kept {len(df)} of {n} linkages (no shared detections)', flush=True)
    return df


def cmd_link(a):
    import os, tempfile
    hyps = hypothesis_grid(a.r_min, a.r_max, a.n_r, a.rdot_max, a.n_rdot)
    kw = _linker_kwargs(a)
    t0 = time.time()
    use_gpu = {'auto': None, 'gpu': True, 'cpu': False}[a.device]
    B = Backend(use_gpu)
    det = read_table(a.detections).reset_index(drop=True)
    if a.drop_known:
        from .ppdb import known_mask
        kn = known_mask(det)
        det = det[~kn].reset_index(drop=True)
        print(f'drop-known: removed {int(kn.sum())} detections of known objects (ssObjectId set), '
              f'{len(det)} left', flush=True)
    mask = purify.thin_exposures(det, a.thin_gap, a.thin_repeats)
    linked = det[mask].reset_index(drop=True)
    if not mask.all():
        print(f'thinning: linking {mask.sum()} of {len(det)} detections (at most {a.thin_repeats} exposures '
              f'of a field per {a.thin_gap:g} min)', flush=True)
    if a.window_nights:
        from .rolling import rolling, window_starts
        if a.tref is not None:
            raise SystemExit('--tref cannot be combined with --window-nights (each window uses its own epoch)')
        kw.pop('tref')
        n = len(window_starts(linked.night.values, a.window_nights, a.step_nights))
        print(f'{B}: {n} windows of {a.window_nights} nights, step {a.step_nights}; {len(hyps)} hypotheses each',
              flush=True)
        df = rolling(linked, a.window_nights, a.step_nights, hyps, a.chi2_iters,
                     a.chi2_max if a.chi2_max is not None and a.chi2_max >= 0 else None, a.merge, a.merge_chi2,
                     backend=B, workers=a.workers, verbose=a.verbose, progress=a.progress,
                     progress_interval=a.progress_interval, tracklet_workers=a.tracklet_workers,
                     rate_bands=a.rate_bands, rate_edges=a.rate_edges, rate_overlap=a.rate_overlap,
                     gpus=parse_gpus(a.gpus) if B.gpu else None,
                     hyp_split=a.hyp_split if a.hyp_split == 'auto' else int(a.hyp_split), **kw)
        df = _postprocess(df, det, mask, a, B)
        write_result(df, a.output)
        print(f'wrote {len(df)} linkages to {a.output} (total {time.time() - t0:.0f}s)')
        return
    import shutil
    from .rolling import build_tracklets
    linked = linked.sort_values('night', kind='stable').reset_index(drop=True)
    store = build_tracklets(linked, kw, a.tracklet_workers, a.rate_bands, a.rate_edges, a.rate_overlap, a.progress,
                            a.progress_interval, what='shared by all hypotheses')
    try:
        cands, L = _link_store(a, linked, store, hyps, kw, B, t0)
    finally:
        shutil.rmtree(store.directory, ignore_errors=True)
    t1 = time.time()
    cl = HelioLinC.merge(cands)
    print(f'hypotheses done in {t1 - t0:.0f}s; {len(cl)} unique candidates; chi2 refinement ...', flush=True)
    df = L.finalize(cl, a.chi2_iters, progress=a.progress, progress_interval=a.progress_interval)
    df = _postprocess(df, det, mask, a, B)
    write_result(df, a.output)
    print(f'wrote {len(df)} linkages to {a.output} (chi2 {time.time() - t1:.0f}s, total {time.time() - t0:.0f}s)')


def _link_store(a, linked, store, hyps, kw, B, t0):
    """Hypotheses x rate bands of the store, in this process or over a pool; returns (candidates, linker)."""
    bands = store.bands
    kw.pop('tracklets', None)
    gpus = parse_gpus(a.gpus) if B.gpu else None
    multi_gpu = bool(gpus) and len(gpus) > 1
    nh = len(hyps)*len(bands)
    print(f'{B}: {len(hyps)} hypotheses' + (f' x {len(bands)} rate bands' if len(bands) > 1 else ''), flush=True)
    if not multi_gpu and (B.gpu or a.workers <= 1):
        cands = []
        nc = 0
        with np.errstate(all='ignore'), Progress(nh, 'hypotheses', a.progress, interval=a.progress_interval,
                                                 unit='hypotheses') as bar:
            for b, pb in enumerate(bands):
                L = None
                L = HelioLinC(linked, backend=B, tracklets=pb, **kw)
                tag = f'band {b + 1}/{len(bands)}, ' if len(bands) > 1 else ''
                for n, h in enumerate(hyps):
                    cands.append(L.link_hypothesis(*h))
                    nc += len(cands[-1])
                    bar.update(b*len(hyps) + n + 1, f'{tag}r={h[0]:.3g} au, rdot={h[1]:+.3g} au/d; {nc} clusters so far')
                    if a.verbose and n % 20 == 0:
                        bar.write(f'  {tag}hypothesis {n}/{len(hyps)}  {time.time() - t0:.0f}s')
    else:
        from multiprocessing import get_context
        ctx = get_context('spawn')
        from .rolling import share_arrays
        shared = share_arrays(linked, (), store.directory)
        if multi_gpu:
            nproc, devq = len(gpus), ctx.Queue()
            for g in gpus:
                devq.put(g)
            what = f'{nproc} GPUs {",".join(map(str, gpus))}'
        else:
            nproc, devq, what = a.workers, None, f'{a.workers} processes'
        size = max(1, len(hyps)//(4*nproc))
        jobs = [(b, hyps[k:k + size]) for b in range(len(bands)) for k in range(0, len(hyps), size)]
        with ctx.Pool(nproc, initializer=_init, initargs=(shared, kw, devq, multi_gpu)) as pool:
            cands, done = [], 0
            with Progress(nh, f'hypotheses ({what})', a.progress, interval=a.progress_interval,
                          unit='hypotheses') as bar:
                for (b, hs), c in zip(jobs, pool.imap(_work, jobs)):
                    cands.extend(c)
                    done += len(hs)
                    bar.update(done)
        L = HelioLinC(linked, backend=B, tracklets=np.zeros((0, 2), np.int64), **kw)
    return cands, L


def motion_args(g):
    g.add_argument('--min-motion', type=float, default=0.05, metavar='ARCSEC_PER_H',
                   help='drop linkages moving slower than this on the sky (static sources); 0 turns the cut off. '
                        'Bound objects out to 300 au move at least ~0.1"/h; turn it off when looking for '
                        'objects near their stationary points')
    g.add_argument('--min-motion-nsigma', type=float, default=3.0,
                   help='drop only if rate + N sigma is still below --min-motion')


def cmd_motion(a):
    from .motion import min_motion_cut
    det = read_table(a.detections)
    df = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
    out, n = min_motion_cut(df, det, a.min_motion, a.min_motion_nsigma)
    r = out.motion_arcsec_h.values
    print(f'{len(df)} linkages; median rate {np.nanmedian(r) if len(r) else np.nan:.3g}"/h; '
          f'{np.sum(r < 0.05)} below 0.05"/h' + (f'; dropped {n}' if a.min_motion else ''))
    write_result(out, a.output)
    print(f'wrote {len(out)} linkages to {a.output}')


def cmd_simulate(a):
    df = make_synthetic(n_mba=a.n_mba, n_neo=a.n_neo, stations=a.stations, false_per_visit=a.false_per_visit,
                        field_deg=a.field_deg, seed=a.seed, n_iso=a.n_iso, n_comet=a.n_comet)
    df.to_csv(a.output, index=False)
    print(f'wrote {len(df)} detections ({a.stations} station(s)) to {a.output}')


def cmd_evaluate(a):
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)   # pandas string ids -> object
    print(evaluate(det, res, min_nights=a.min_nights).to_string(index=False))

def cmd_difi(a):
    from . import findability as fi
    det = read_table(a.detections)
    if 'obj' not in det:
        raise SystemExit('detections need a truth column obj (heliolinc3d-gpu ppdb --truth adds one)')
    f = fi.findable_objects(det, metric=a.metric, min_nights=a.min_nights, tracklet_min_obs=a.tracklet_min_obs,
                            max_obs_separation=a.max_obs_separation/24, min_angular_sep=a.min_angular_sep,
                            min_obs=a.min_obs, min_nightly_obs=a.min_nightly_obs, window_nights=a.window_nights)
    L = None
    if a.result:
        res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
        L = fi.classify_linkages(det, res, a.contamination, a.linkage_min_obs)
        f = fi.per_object(f, L)
    print(fi.summarize(f, L, a.chi2_cuts if L is not None else ()).to_string(index=False))
    if a.output:
        ext = '.' + a.format
        (f.to_parquet if a.format == 'parquet' else f.to_csv)(f'{a.output}_objects{ext}', index=False)
        msg = f'wrote {a.output}_objects{ext}'
        if L is not None:
            write_result(L, f'{a.output}_linkages{ext}')
            msg += f' and {a.output}_linkages{ext}'
        print(msg)

def _sarc_checked(a):
    from . import sarc
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
    if a.chi2_max is not None and len(res):
        res = res[res.chi2_red < a.chi2_max].reset_index(drop=True)
    with np.errstate(all='ignore'):
        chk = sarc.check_linkages(det, res, sigma=a.sigma, known_column=a.known_column)
    return det, chk


def cmd_sarc(a):
    _, chk = _sarc_checked(a)
    write_result(chk, a.output)       # before printing, so a closed pipe cannot lose the report
    n = len(chk)
    print(f'{n} linkages checked; {int(chk.sarc_ok.sum()) if n else 0} pass the Rubin SARC / MPC ITF criteria, '
          f'{int(chk.sarc_unique.sum()) if n else 0} of them without shared detections')
    if n:
        if chk.sarc_ok.any():
            print(chk[chk.sarc_ok].sarc_rule.value_counts().rename('passing, by rule').to_string())
        top = chk[~chk.sarc_ok].sarc_reason.str.replace(r'[-\d.]+', '#', regex=True).value_counts().head(8)
        print(top.rename('failing, by reason').to_string())
    print(f'wrote {a.output}')


def cmd_ades(a):
    from . import ades
    det, chk = _sarc_checked(a)
    sel = chk if a.all else chk[chk.sarc_unique]
    col = 'obsIds' if a.all else 'submit_obsIds'
    head = ades.header(a.submitter, a.institution, a.measurer or (), a.funding, a.comment)
    rows = ades.ades_rows(det, sel, col, a.trksub_prefix, a.trksub_start)
    paths = ades.write_batches(a.output, rows, head, det, a.max_objects, int(a.max_mb * 1e6), vet=not a.no_vet)
    print(f'wrote {rows.trkSub.nunique()} linkages, {len(rows)} detections to {", ".join(paths)} '
          f'({"all linkages, unchecked" if a.all else "SARC-passing linkages without shared detections"})')
    print(f'next --trksub-start {a.trksub_start + rows.trkSub.nunique()}')


def cmd_submit(a):
    from . import submit
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
    rep, summ = submit.run(
        det, res, a.output, a.submitter, a.institution, a.measurer or (), a.funding, a.comment, a.trksub_prefix,
        a.trksub_start, a.chi2_max, a.sigma, not a.no_identify, a.radius, a.per_link, a.mpc_code, not a.no_x05,
        a.x05_since, a.known, a.max_objects, int(a.max_mb * 1e6), a.cache, known_column=a.known_column)
    print('status of the checked linkages:')
    for k, v in summ['status'].items():
        print(f'  {k:28s} {v}')
    for k, v in summ['written'].items():
        print(f'wrote {k}: {", ".join(v)}')
    print(f'wrote {a.output}/report.csv and summary.json; next --trksub-start {summ["next_trksub_start"]}')

def cmd_orbits(a):
    from . import orbits
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
    if a.chi2_max is not None and len(res):
        res = res[res.chi2_red < a.chi2_max].reset_index(drop=True)
    orb = orbits.export(a.output, det, res, a.fitter, 'obsIds', a.trksub_prefix, a.trksub_start)
    bound = int((orb.e < 1).sum())
    print(f'wrote {len(orb)} linkages ({bound} with bound orbits) for {", ".join(a.fitter)} to {a.output}/; '
          f'elements in {a.output}/orbits.csv')

def cmd_find_orb(a):
    from . import findorb
    if a.action == 'install':
        findorb.install(a.prefix, a.src, a.update, a.jobs)
        return
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.to_numpy().dtype)
    if a.chi2_max is not None and len(res):
        res = res[res.chi2_red < a.chi2_max].reset_index(drop=True)
    tab = findorb.fit(det, res, a.output, a.fo, a.fo_data, a.workers, a.timeout, 'obsIds', a.trksub_prefix,
                      a.trksub_start, a.jpl_eph, outlier_arcsec=a.outlier_arcsec)
    tab = findorb.judge(tab, a.max_rms, a.max_outliers, None if a.allow_unbound else 1.0)
    tab.to_csv(f'{a.output}/find_orb.csv', index=False)
    print(f'{int(tab.fo_pass.sum())}/{len(tab)} fits pass; table in {a.output}/find_orb.csv')

# ---------------------------------------------------------------------------------------------- parser

class _Fmt(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults, except for flags and unset (None) options whose help text explains the default."""
    def _get_help_string(self, action):
        if action.default in (None, False, argparse.SUPPRESS) or action.option_strings == []:
            return action.help
        return super()._get_help_string(action)


def build_parser():
    p = argparse.ArgumentParser(prog='heliolinc3d-gpu', description='HelioLinC (r, rdot) linking on CPU or GPU.')
    p.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('simulate', help='write a small synthetic survey (with truth column obj)',
                       formatter_class=_Fmt)
    s.add_argument('output', help='CSV file to write')
    s.add_argument('--n-mba', type=int, default=200, help='main-belt objects')
    s.add_argument('--n-neo', type=int, default=20, help='near-Earth objects')
    s.add_argument('--n-iso', type=int, default=0, help='interstellar objects (hyperbolic, 10-60 km/s excess speed)')
    s.add_argument('--n-comet', type=int, default=0, help='near-parabolic comets (|1/a| < 0.002 /au, either sign)')
    s.add_argument('--stations', type=int, default=1, choices=(1, 2), help='1: Earth; 2: Earth + L2-like')
    s.add_argument('--false-per-visit', type=int, default=200, help='false detections per visit')
    s.add_argument('--field-deg', type=float, default=8.0, help='field half-width [deg]')
    s.add_argument('--seed', type=int, default=1, help='random seed')
    s.set_defaults(func=cmd_simulate)

    c = sub.add_parser('ppdb', help='convert Rubin PPDB detections (csv/parquet) into linker input',
                       formatter_class=_Fmt)
    from . import ppdb
    ppdb.add_arguments(c)
    c.set_defaults(func=ppdb.run)

    l = sub.add_parser('link', help='link detections', formatter_class=_Fmt)
    l.add_argument('detections', help='.csv/.csv.gz/.parquet with obsId,time,RA,DEC,night,x_obs,y_obs,z_obs')
    l.add_argument('-o', '--output', default='linkages.csv', help='.csv, .parquet or .pkl')
    g = l.add_argument_group('hypotheses')
    g.add_argument('--r-min', type=float, default=0.8, help='smallest r [au]')
    g.add_argument('--r-max', type=float, default=4.0, help='largest r [au]')
    g.add_argument('--n-r', type=int, default=20, help='number of log-spaced r values')
    g.add_argument('--rdot-max', type=float, default=0.02, help='largest |rdot| [au/day]')
    g.add_argument('--n-rdot', type=int, default=9, help='number of rdot values')
    g.add_argument('--roots', type=int, nargs='+', default=[1, -1], choices=(1, -1), help='sphere roots: 1 far, -1 near')
    g.add_argument('--tref', type=float, default=None, help='reference epoch [MJD]; middle of the window if unset')
    g = l.add_argument_group('physics')
    g.add_argument('--no-light-time', action='store_true', help='disable light-time correction')
    g.add_argument('--sc-iter', type=int, default=2, help='self-consistency iterations of r(t)')
    g = l.add_argument_group('tracklets')
    g.add_argument('--dtmin', type=float, help='min pair separation [day]; 5 min if unset')
    g.add_argument('--dtmax', type=float, help='max pair separation [day]; 2 h if unset')
    g.add_argument('--ratemax-deg', type=float, help='max rate [deg/day]; 3 if unset')
    g.add_argument('--ratemin-deg', type=float, help='min rate [deg/day]; 0.001 if unset')
    g.add_argument('--batch-pairs', default='auto',
                   help='tracklets per GPU batch in each hypothesis: auto = a quarter of the free GPU memory (as CuPy '
                        'reports it) at ~2 kB per tracklet; a number; or 0 for all at once')
    g.add_argument('--rate-range', type=float, nargs=2, metavar=('MIN', 'MAX'), default=None,
                   help='tracklet rate range [deg/day]; 0.001 3 if unset (same as --ratemin-deg/--ratemax-deg)')
    g.add_argument('--rate-bands', type=int, default=1,
                   help='link the tracklets in this many rate bands, one after another, with equal numbers of '
                        'tracklets per band; bounds memory per hypothesis')
    g.add_argument('--rate-edges', type=float, nargs='+', default=None, metavar='RATE',
                   help='explicit rate band edges [deg/day] instead of --rate-bands, e.g. 0.001 0.1 0.3 1 3')
    g.add_argument('--rate-overlap', type=float, default=0.5,
                   help='neighbouring rate bands overlap by this factor (band k: edge_k/(1+f) .. edge_k+1*(1+f)), so '
                        'an object whose rate changes by less keeps all its tracklets in one band')
    g.add_argument('--tracklet-workers', type=int, default=0,
                   help='processes for building tracklets, one night per task (0: all CPUs); with --window-nights '
                        'the tracklets of every night are built once and reused by all windows')
    g.add_argument('--drop-known', action='store_true',
                   help='do not link detections already associated with a known Solar System object (ssObjectId '
                        'set); same as ppdb --drop-known, for an existing detection file')
    g.add_argument('--thin-gap', type=float, default=30.0,
                   help='deep-drilling thinning: window [min] in which at most --thin-repeats exposures of one '
                        'field are linked; 0 keeps all')
    g.add_argument('--thin-repeats', type=int, default=3, help='exposures of one field linked per --thin-gap window')
    g.add_argument('--reattach-arcsec', type=float, default=1.0,
                   help='add thinned detections back to linkages whose orbit passes within this [arcsec]; 0 disables')
    g.add_argument('--cross-station', action='store_true', help='also pair detections of different stations')
    g.add_argument('--max-baseline', type=float, default=0.0, help='max station separation [au]')
    g.add_argument('--rho-floor', type=float, help='closest range [au] for the cross-station parallax widening; 0.05 if unset')
    g = l.add_argument_group('clustering and filtering')
    g.add_argument('--cr', type=float, default=0.002, help='clustering radius [au] at 1 au range')
    g.add_argument('--rate-index', choices=('auto', 'on', 'off'), default='auto',
                   help='with several tracklet batches, sort them by sky rate once so each hypothesis streams only '
                        'tracklets that can pass its speed pre-selection (same results). auto: on a GPU when the '
                        'index (12 bytes per tracklet) fits in a quarter of the free RAM')
    g.add_argument('--radial', choices=('sundman', 'rk4'), default='sundman',
                   help="solution of the radial Kepler equation r'' = -GM/r^2 + h^2/r^3 for r(t): sundman (default) "
                        'is exact for any window length (Sundman regularisation + Laguerre-Conway iteration); rk4 '
                        'uses fixed Runge-Kutta steps (see --rk4-steps)')
    g.add_argument('--rk4-steps', default='auto', metavar='auto|N',
                   help='steps of --radial rk4. auto (default): at most 0.875 days per step over the window (8 for '
                        'a 14-night window, at least 8); or a fixed number')
    g.add_argument('--vinf-max', type=float, default=0.0, metavar='KM_S',
                   help='also admit unbound arrows up to this hyperbolic excess speed [km/s] (v^2 < 2GM/r + vinf^2); '
                        '0 keeps bound orbits only. For dedicated comet/interstellar-object searches, with a wider '
                        '--rdot-max (see the Unbound objects guide)')
    g.add_argument('--rho-min', type=float, default=0.0, metavar='AU',
                   help='drop arrows with a detection closer than this to the observer [au]; 0 (default) keeps all. '
                        '0.02 (about 8 lunar distances) removes the very slow hypotheses whose r(t) crosses the '
                        "observer's distance from the Sun, at the price of objects that close")
    g.add_argument('--cr-scale', choices=('down', 'range', 'off'), default='down',
                   help='scale the clustering radius with the median range rho of each hypothesis: down = cr*min(1, '
                        'rho) (close objects only), range = cr*rho (also distant objects: Centaurs, giant-planet '
                        'Trojans, TNOs), off = cr')
    g.add_argument('--fixed-radius', action='store_true', help='same as --cr-scale off')
    g.add_argument('--tscale', type=float, default=None, help='velocity scale [day]; a quarter of the window if unset')
    g.add_argument('--min-samples', type=int, default=3, help='DBSCAN min_samples')
    g.add_argument('--min-nights', type=int, default=3, help='minimum distinct nights per linkage')
    g.add_argument('--split-levels', type=int, default=3,
                   help='re-cluster clusters holding two detections of one exposure with half the radius, up to this many times')
    g.add_argument('--trim', type=float, default=0.25, help='tail fraction trimmed from the mean state')
    g.add_argument('--var-limit', type=float, default=None, help='max cluster position spread [au^2]; no limit if unset')
    g.add_argument('--chi2-iters', type=int, default=100, help='maximum Levenberg-Marquardt iterations')
    g.add_argument('--chi2-max', type=float, default=10.0,
                   help='keep linkages with chi2_red below this; a negative value keeps all')
    g.add_argument('--chi2-max-3night', type=float, default=2.0,
                   help='stricter chi2_red limit for linkages spanning exactly 3 nights; a negative value disables')
    motion_args(g)
    g.add_argument('--keep-overlaps', action='store_true',
                   help='keep linkages that share detections (default: exclusive, best linkage first)')
    g = l.add_argument_group('rolling windows')
    g.add_argument('--window-nights', type=int, default=None,
                   help='link in rolling windows of this many nights; one window over all data if unset')
    g.add_argument('--step-nights', type=int, default=1, help='shift between rolling windows [nights]')
    g.add_argument('--merge', choices=('union', 'subset', 'exact', 'none'), default='union',
                   help='combine windows: join overlapping linkages into refitted arcs (union), drop contained '
                        'subsets (subset), drop repeated sets (exact), or keep all')
    g.add_argument('--merge-chi2', type=float, default=10.0, help='merging only among linkages below this chi2_red; joined arcs must also fit below it')
    g = l.add_argument_group('execution')
    g.add_argument('--device', choices=('auto', 'gpu', 'cpu'), default='auto', help='array backend')
    g.add_argument('--workers', type=int, default=1, help='CPU processes: over hypotheses, or over windows when rolling '
                   '(and over the hypotheses of each window when there are fewer than ~4 windows per process; '
                   'see --hyp-split); ignored on GPU')
    g.add_argument('--hyp-split', default='auto', metavar='auto|N',
                   help='rolling windows on CPU processes: cut the hypotheses of every window into N chunks that run '
                        'on any process (1: whole windows only). auto: split only when there are fewer than ~4 '
                        'windows per process. Same linkages either way')
    g.add_argument('--gpus', default=None,
                   help="GPUs to use, one process each: 'all' or ids like 0,1,2 (windows, or without windows "
                        "hypotheses, are spread over them); default: the current GPU only")
    g.add_argument('-v', '--verbose', action='store_true', help='extra per-window and per-hypothesis lines')
    g.add_argument('--progress', choices=('auto', 'bar', 'log', 'off'), default='auto',
                   help='progress with ETA on stderr: a bar on a terminal (auto), a line every '
                        '--progress-interval seconds (log, the auto choice when stderr is a file), or none')
    g.add_argument('--progress-interval', type=float, default=30.0, help='seconds between progress lines in log mode')
    l.set_defaults(func=cmd_link)

    m = sub.add_parser('motion', formatter_class=_Fmt,
                       help='add apparent sky rates to a result; optionally drop slow (static) linkages')
    m.add_argument('detections', help='linker input detections')
    m.add_argument('result', help='output of heliolinc3d-gpu link')
    m.add_argument('-o', '--output', required=True, help='.csv, .parquet or .pkl')
    motion_args(m)
    m.set_defaults(func=cmd_motion)

    e = sub.add_parser('evaluate', help='score a result against the truth column obj',
                       formatter_class=_Fmt)
    e.add_argument('detections', help='detections with truth column obj')
    e.add_argument('result', help='output of heliolinc3d-gpu link')
    e.add_argument('--min-nights', type=int, default=3, help='nights needed to count an object as findable')
    e.set_defaults(func=cmd_evaluate)

    d = sub.add_parser('difi', help='findable objects, and completeness and purity of a result (difi-style)',
                       formatter_class=_Fmt)
    d.add_argument('detections', help='detections with truth column obj')
    d.add_argument('result', nargs='?', default=None, help='output of heliolinc3d-gpu link; findability only if omitted')
    d.add_argument('-o', '--output', default=None, help='prefix for <prefix>_objects.<fmt> and <prefix>_linkages.<fmt>')
    d.add_argument('--format', choices=('csv', 'parquet'), default='csv', help='file format of the -o tables')
    g = d.add_argument_group('findability')
    g.add_argument('--metric', choices=('tracklets', 'singletons', 'sarc'), default='tracklets',
                   help='tracklets: tracklets on min-nights nights; singletons: min-obs detections on min-nights '
                        'nights; sarc: the detection pattern of the Rubin SARC criteria (other options ignored)')
    g.add_argument('--min-nights', type=int, default=3, help='nights needed')
    g.add_argument('--tracklet-min-obs', type=int, default=2, help='detections per tracklet')
    g.add_argument('--max-obs-separation', type=float, default=1.5, help='max time between tracklet detections [h]')
    g.add_argument('--min-angular-sep', type=float, default=1.0, help='min tracklet motion [arcsec]')
    g.add_argument('--min-obs', type=int, default=6, help='detections needed (singletons metric)')
    g.add_argument('--min-nightly-obs', type=int, default=1,
                   help='detections per night when exactly min-nights nights (singletons metric)')
    g.add_argument('--window-nights', type=int, default=None,
                   help='pattern must fit in this many consecutive nights; whole data set if unset')
    g = d.add_argument_group('linkage scoring')
    g.add_argument('--contamination', type=float, default=20.0, help='max contamination of a found linkage [%%]')
    g.add_argument('--linkage-min-obs', type=int, default=6, help='detections of the object needed in a linkage')
    g.add_argument('--chi2-cuts', type=float, nargs='+', default=[np.inf, 10.0], help='chi2_red limits to report')
    d.set_defaults(func=cmd_difi)

    def batch_args(q, vet=True):
        q.add_argument('--max-objects', type=int, default=10000, help='objects per ADES file (ssp-vet limit)')
        q.add_argument('--max-mb', type=float, default=100.0, help='MB per ADES file (ssp-vet limit)')
        if vet:
            q.add_argument('--no-vet', action='store_true',
                           help='skip the check that every X05 row matches a catalogue detection')

    def sarc_args(q):
        q.add_argument('detections', help='detections (from heliolinc3d-gpu ppdb)')
        q.add_argument('result', help='output of heliolinc3d-gpu link')
        q.add_argument('--chi2-max', type=float, default=1.6,
                       help='only check linkages with linker chi2_red below this (purity: 1 gave no mixed linkages on PPDB data)')
        q.add_argument('--sigma', choices=('catalog', 'linker'), default='catalog',
                       help='uncertainties for chi2/dof: ADES catalog errors with 0.01" floor, or sigma_arcsec')
        q.add_argument('--known-column', default=None,
                       help='detection column naming already-attributed objects; such linkages fail (e.g. obj)')

    q = sub.add_parser('sarc', help='check linkages against Rubin SARC and MPC ITF-to-ITF criteria',
                       formatter_class=_Fmt)
    sarc_args(q)
    q.add_argument('-o', '--output', default='sarc.csv', help='per-linkage report (.csv, .parquet, .pkl)')
    q.set_defaults(func=cmd_sarc)

    q = sub.add_parser('ades', help='write SARC-passing linkages as ADES PSV for Rubin X05', formatter_class=_Fmt)
    sarc_args(q)
    q.add_argument('-o', '--output', default='submission.psv', help='ADES PSV file')
    q.add_argument('--submitter', required=True, help='submitter name, e.g. "A. Astronomer"')
    q.add_argument('--institution', required=True, help='submitter institution')
    q.add_argument('--measurer', action='append', help='measurer name (repeat); the submitter if unset')
    q.add_argument('--funding', default=None, help='fundingSource header line')
    q.add_argument('--comment', default='Rubin Prompt Products Database DiaSources',
                   help='header comment naming the data product used')
    q.add_argument('--trksub-prefix', default='HL', help='personal trkSub prefix (trkSubs have 8 characters)')
    q.add_argument('--trksub-start', type=int, default=0, help='first trkSub number; continue across batches')
    q.add_argument('--all', action='store_true', help='write every linkage, not only SARC-passing ones')
    batch_args(q)
    q.set_defaults(func=cmd_ades)

    q = sub.add_parser('submit', formatter_class=_Fmt,
                       help='pipeline: SARC check, known objects (JPL), X05 reports (sbx.dirac.dev), ADES batches')
    sarc_args(q)
    q.add_argument('-o', '--output', default='submission', help='output directory')
    q.add_argument('--submitter', default=None, help='submitter name; without it only the report is written')
    q.add_argument('--institution', default=None, help='submitter institution')
    q.add_argument('--measurer', action='append', help='measurer name (repeat); the submitter if unset')
    q.add_argument('--funding', default=None, help='fundingSource header line')
    q.add_argument('--comment', default='Rubin Prompt Products Database DiaSources',
                   help='header comment naming the data product used')
    q.add_argument('--trksub-prefix', default='HL', help='personal trkSub prefix (trkSubs have 8 characters)')
    q.add_argument('--trksub-start', type=int, default=0, help='first trkSub number; continue across batches')
    q.add_argument('--known', choices=('skip', 'designated'), default='skip',
                   help='known objects not yet reported by X05 for these dates: leave out, or write known.psv '
                        'with permID/provID')
    q.add_argument('--no-identify', action='store_true', help='do not look up known objects (JPL sb_ident)')
    q.add_argument('--radius', type=float, default=2.0, help='identification radius [arcsec]')
    q.add_argument('--per-link', type=int, default=1, help='exposures per linkage to check against JPL')
    q.add_argument('--mpc-code', default='X05', help='observatory code of the detections')
    q.add_argument('--no-x05', action='store_true', help='do not check X05 reports (sbx.dirac.dev)')
    q.add_argument('--x05-since', default=None, help='only X05 submissions sent on or after this date (YYYY-MM-DD)')
    q.add_argument('--cache', default=None, help='cache directory for JPL answers (default OUTPUT/cache)')
    batch_args(q, vet=False)
    q.set_defaults(func=cmd_submit)

    q = sub.add_parser('orbits', formatter_class=_Fmt,
                       help='observations and initial orbits of linkages for find_orb, GRSS and layup')
    q.add_argument('detections', help='detections (from heliolinc3d-gpu ppdb)')
    q.add_argument('result', help='output of heliolinc3d-gpu link')
    q.add_argument('-o', '--output', default='orbits', help='output directory (one subdirectory per fitter)')
    q.add_argument('--fitter', nargs='+', choices=('find_orb', 'grss', 'layup'),
                   default=['find_orb', 'grss', 'layup'], help='fitters to write inputs for')
    q.add_argument('--chi2-max', type=float, default=1.6, help='only linkages with chi2_red below this')
    q.add_argument('--trksub-prefix', default='HL',
                   help='trkSub prefix; with the same prefix, start and --chi2-max as `ades --all` the trkSubs match')
    q.add_argument('--trksub-start', type=int, default=0, help='first trkSub number')
    q.set_defaults(func=cmd_orbits)

    q = sub.add_parser('find-orb', formatter_class=_Fmt,
                       help='build find_orb (install) or fit linkages with it (fit)')
    fsub = q.add_subparsers(dest='action', required=True)
    from .findorb import DEFAULT_PREFIX, MAX_RMS, MAX_OUTLIERS, OUTLIER_ARCSEC
    i = fsub.add_parser('install', formatter_class=_Fmt, help="build find_orb's fo from GitHub (git, make, C++17)")
    i.add_argument('--prefix', default=DEFAULT_PREFIX, help='install directory (bin/, lib/, share/findorb/data/)')
    i.add_argument('--src', default=None, help='source checkouts (default PREFIX/src)')
    i.add_argument('--update', action='store_true', help='git pull existing checkouts first')
    i.add_argument('--jobs', type=int, default=4, help='parallel make jobs')
    i.set_defaults(func=cmd_find_orb)
    f = fsub.add_parser('fit', formatter_class=_Fmt, help='fit linkages with find_orb in parallel and judge the fits')
    f.add_argument('detections', help='detections (from heliolinc3d-gpu ppdb)')
    f.add_argument('result', help='output of heliolinc3d-gpu link')
    f.add_argument('-o', '--output', default='find_orb', help='output directory')
    f.add_argument('--chi2-max', type=float, default=1.6, help='only linkages with chi2_red below this')
    f.add_argument('--fo', default=None, help='fo binary (default: the installed one, then fo on PATH)')
    f.add_argument('--fo-data', default=None, help='find_orb data directory (default: next to fo, then ~/.find_orb)')
    f.add_argument('--workers', type=int, default=None, help='parallel runs (default: CPUs, at most 8)')
    f.add_argument('--timeout', type=float, default=300, help='seconds per run')
    f.add_argument('--jpl-eph', default=None, help='JPL DE ephemeris file')
    f.add_argument('--max-rms', type=float, default=MAX_RMS, help='largest RMS residual [arcsec]')
    f.add_argument('--outlier-arcsec', type=float, default=OUTLIER_ARCSEC,
                   help='residual above which an observation counts as an outlier [arcsec] (if also above 3 sigma)')
    f.add_argument('--max-outliers', type=float, default=MAX_OUTLIERS,
                   help='largest fraction of outliers in an accepted fit')
    f.add_argument('--allow-unbound', action='store_true', help='accept significantly unbound fits (e - 3 sigma_e >= 1)')
    f.add_argument('--trksub-prefix', default='HL', help='trkSub prefix')
    f.add_argument('--trksub-start', type=int, default=0, help='first trkSub number')
    f.set_defaults(func=cmd_find_orb)

    q = sub.add_parser('pipeline', formatter_class=_Fmt,
                       help='PPDB tables -> linking -> find_orb -> known and new objects, in one command')
    from . import pipeline
    pipeline.add_arguments(q)
    q.set_defaults(func=pipeline.cmd)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    sys.exit(main())
