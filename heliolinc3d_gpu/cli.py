"""Command line interface: `heliolinc3d-gpu simulate | link | evaluate`."""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from . import __version__
from .backend import Backend
from .linker import HelioLinC, hypothesis_grid
from .synthetic import make_synthetic, evaluate

# ------------------------------------------------------------------------------------------------- io

def read_table(path):
    """Read detections or results from .csv, .csv.gz, .parquet or .pkl."""
    if path.endswith(('.parquet', '.pq')):
        return pd.read_parquet(path)
    if path.endswith(('.pkl', '.pickle')):
        return pd.read_pickle(path)
    return pd.read_csv(path, low_memory=False)


def write_result(df, path):
    """Write a linking result. In CSV the obsIds column is a space-separated list."""
    if path.endswith(('.pkl', '.pickle')):
        df.to_pickle(path)
    elif path.endswith(('.parquet', '.pq')):
        d = df.copy(); d['obsIds'] = [list(map(str, o)) for o in d.obsIds]; d.to_parquet(path)
    else:
        d = df.copy(); d['obsIds'] = [' '.join(map(str, o)) for o in d.obsIds]; d.to_csv(path, index=False)


def read_result(path, id_dtype=None):
    df = read_table(path)
    if len(df) and isinstance(df.obsIds.iloc[0], str):
        df['obsIds'] = [np.array(s.split(), dtype=id_dtype) for s in df.obsIds]
    elif len(df):
        df['obsIds'] = [np.asarray(o, dtype=id_dtype) for o in df.obsIds]
    return df

# --------------------------------------------------------------------------------------- link workers

_L = None


def _init(path, kw):
    global _L
    _L = HelioLinC(read_table(path), backend=Backend(False), **kw)


def _work(h):
    with np.errstate(all='ignore'):
        return _L.link_hypothesis(*h)


def _linker_kwargs(a):
    kw = dict(cr=a.cr, min_samples=a.min_samples, min_nights=a.min_nights, light_time=not a.no_light_time,
              sc_iter=a.sc_iter, roots=tuple(a.roots), mean_state_var_limit=a.var_limit, trim=a.trim,
              rho_scaled_radius=not a.fixed_radius, cross_station=a.cross_station, max_baseline=a.max_baseline,
              tref=a.tref, tscale=a.tscale)
    tk = {}
    for name in ('dtmin', 'dtmax', 'ratemax_deg', 'ratemin_deg', 'rho_floor'):
        v = getattr(a, name)
        if v is not None:
            tk[name] = v
    kw['tracklet_kw'] = tk or None
    return kw


def cmd_link(a):
    hyps = hypothesis_grid(a.r_min, a.r_max, a.n_r, a.rdot_max, a.n_rdot)
    kw = _linker_kwargs(a)
    t0 = time.time()
    use_gpu = {'auto': None, 'gpu': True, 'cpu': False}[a.device]
    B = Backend(use_gpu)
    if a.window_nights:
        from .rolling import rolling, window_starts
        det = read_table(a.detections)
        if a.tref is not None:
            raise SystemExit('--tref cannot be combined with --window-nights (each window uses its own epoch)')
        kw.pop('tref')
        n = len(window_starts(det.night.values, a.window_nights, a.step_nights))
        print(f'{B}: {n} windows of {a.window_nights} nights, step {a.step_nights}; {len(hyps)} hypotheses each',
              flush=True)
        df = rolling(det, a.window_nights, a.step_nights, hyps, a.chi2_iters, a.chi2_max, a.merge, a.merge_chi2,
                     backend=B, workers=a.workers, verbose=a.verbose, **kw)
        write_result(df, a.output)
        print(f'wrote {len(df)} linkages to {a.output} (total {time.time() - t0:.0f}s)')
        return
    if B.gpu or a.workers <= 1:
        L = HelioLinC(read_table(a.detections), backend=B, **kw)
        print(f'{B}: {L.ntracklets} tracklets in {L.t_tracklets:.1f}s; {len(hyps)} hypotheses', flush=True)
        cands = []
        with np.errstate(all='ignore'):
            for n, h in enumerate(hyps):
                cands.append(L.link_hypothesis(*h))
                if a.verbose and n % 20 == 0:
                    print(f'  hypothesis {n}/{len(hyps)}  {time.time() - t0:.0f}s', flush=True)
    else:
        from multiprocessing import get_context
        with get_context('spawn').Pool(a.workers, initializer=_init, initargs=(a.detections, kw)) as pool:
            cands = pool.map(_work, hyps, chunksize=max(1, len(hyps)//(4*a.workers)))
        L = HelioLinC(read_table(a.detections), backend=B, **kw)
        print(f'{B} x {a.workers} processes: {L.ntracklets} tracklets; {len(hyps)} hypotheses', flush=True)
    t1 = time.time()
    cl = HelioLinC.merge(cands)
    print(f'hypotheses done in {t1 - t0:.0f}s; {len(cl)} unique candidates; chi2 refinement ...', flush=True)
    df = L.finalize(cl, a.chi2_iters)
    if len(df) and a.chi2_max is not None:
        df = df[df.chi2_red < a.chi2_max].reset_index(drop=True)
    write_result(df, a.output)
    print(f'wrote {len(df)} linkages to {a.output} (chi2 {time.time() - t1:.0f}s, total {time.time() - t0:.0f}s)')


def cmd_simulate(a):
    df = make_synthetic(n_mba=a.n_mba, n_neo=a.n_neo, stations=a.stations, false_per_visit=a.false_per_visit,
                        field_deg=a.field_deg, seed=a.seed)
    df.to_csv(a.output, index=False)
    print(f'wrote {len(df)} detections ({a.stations} station(s)) to {a.output}')


def cmd_evaluate(a):
    det = read_table(a.detections)
    res = read_result(a.result, id_dtype=det.obsId.dtype)
    print(evaluate(det, res, min_nights=a.min_nights).to_string(index=False))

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
    s.add_argument('--stations', type=int, default=1, choices=(1, 2), help='1: Earth; 2: Earth + L2-like')
    s.add_argument('--false-per-visit', type=int, default=200, help='false detections per visit')
    s.add_argument('--field-deg', type=float, default=8.0, help='field half-width [deg]')
    s.add_argument('--seed', type=int, default=1, help='random seed')
    s.set_defaults(func=cmd_simulate)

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
    g.add_argument('--cross-station', action='store_true', help='also pair detections of different stations')
    g.add_argument('--max-baseline', type=float, default=0.0, help='max station separation [au]')
    g.add_argument('--rho-floor', type=float, help='closest range [au] for the cross-station parallax widening; 0.05 if unset')
    g = l.add_argument_group('clustering and filtering')
    g.add_argument('--cr', type=float, default=0.002, help='clustering radius [au] at 1 au range')
    g.add_argument('--fixed-radius', action='store_true', help='do not scale the radius with range')
    g.add_argument('--tscale', type=float, default=None, help='velocity scale [day]; a quarter of the window if unset')
    g.add_argument('--min-samples', type=int, default=3, help='DBSCAN min_samples')
    g.add_argument('--min-nights', type=int, default=3, help='minimum distinct nights per linkage')
    g.add_argument('--trim', type=float, default=0.25, help='tail fraction trimmed from the mean state')
    g.add_argument('--var-limit', type=float, default=None, help='max cluster position spread [au^2]; no limit if unset')
    g.add_argument('--chi2-iters', type=int, default=100, help='maximum Levenberg-Marquardt iterations')
    g.add_argument('--chi2-max', type=float, default=None, help='keep linkages with chi2_red below this; keep all if unset')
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
    g.add_argument('--workers', type=int, default=1, help='CPU processes: over hypotheses, or over windows when rolling (ignored on GPU)')
    g.add_argument('-v', '--verbose', action='store_true', help='progress output')
    l.set_defaults(func=cmd_link)

    e = sub.add_parser('evaluate', help='score a result against the truth column obj',
                       formatter_class=_Fmt)
    e.add_argument('detections', help='detections with truth column obj')
    e.add_argument('result', help='output of heliolinc3d-gpu link')
    e.add_argument('--min-nights', type=int, default=3, help='nights needed to count an object as findable')
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    sys.exit(main())
