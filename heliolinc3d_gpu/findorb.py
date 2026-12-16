"""Install and run Bill Gray's find_orb (`fo`) on linkages, and judge its fits.

find_orb (https://www.projectpluto.com/find_orb.htm, https://github.com/Bill-Gray/find_orb) is a least-squares
orbit fitter with full perturbations. We use its non-interactive program `fo` as an independent check of the
linker's orbits: a linkage of one real object fits with residuals at the astrometric noise level and all (or nearly
all) observations kept; a false or mixed linkage does not.

Three parts:

- `install(prefix)`: clones `lunar`, `jpl_eph`, `sat_code` and `find_orb` from GitHub and builds `fo` (no curses
  needed) into `prefix/bin`, with find_orb's data files in `prefix/share/findorb/data`. Needs git, make and a C++17
  compiler.
- `fit(det, linkages, outdir)`: writes one ADES PSV file per linkage (as `heliolinc3d-gpu orbits` does) and runs
  `fo` on all of them in parallel, each starting from the linker's state vector. Every worker gets its own find_orb
  configuration directory (`fo` writes scratch files there), so runs do not interfere.
- `judge(table)`: accepts or rejects each fit by RMS, fraction of observations that are not outliers, and
  eccentricity.

The result table has one row per linkage: `trkSub`, `fo_ok` (find_orb produced an orbit), `fo_a`, `fo_e`, `fo_i`,
`fo_q`, `fo_H` and their sigmas, `fo_rms` (unweighted RMS residual, arcsec), `fo_wrms` (weighted), `fo_used`,
`fo_count`, `fo_max_resid` (largest residual of a used observation, arcsec), `fo_n_outliers` (observations with
residuals above 0.5" and above 3 sigma), `fo_arc_days`, `fo_p_neo`, `fo_moid_earth`, `fo_start` (`linker` or `find_orb`: which
initial orbit gave the kept fit), `fo_error`, and after `judge` `fo_pass` and `fo_reason`.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import ades
from .orbits import write_find_orb

REPOS = ('lunar', 'jpl_eph', 'sat_code', 'find_orb')
GITHUB = 'https://github.com/Bill-Gray'
DEFAULT_PREFIX = os.path.join('~', '.heliolinc3d_gpu', 'find_orb')

#: acceptance defaults (see `judge`)
MAX_RMS = 0.3          # arcsec
MAX_OUTLIERS = 0.1     # largest fraction of observations that may be outliers
MAX_E = 1.0            # bound orbits only
OUTLIER_ARCSEC = 0.5   # residual that makes an observation an outlier ...
OUTLIER_NSIGMA = 3.0   # ... if it is also this many times the observation's uncertainty
E_NSIGMA = 3.0         # an orbit is unbound if e - E_NSIGMA * sigma_e >= MAX_E
RETRY_RMS = MAX_RMS    # refit from find_orb's own orbit when the RMS is above this [arcsec] ...
RETRY_OUTLIERS = MAX_OUTLIERS  # ... or the outlier fraction above this


# ----------------------------------------------------------------------------------------------- install

def _run(cmd, cwd=None, log=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log is not None:
        log.write(f'$ {" ".join(cmd)}  (in {cwd})\n{p.stdout}\n')
    if p.returncode:
        tail = '\n'.join(p.stdout.strip().splitlines()[-20:])
        raise RuntimeError(f'command failed ({p.returncode}): {" ".join(cmd)} in {cwd}\n{tail}')
    return p.stdout


def install(prefix=DEFAULT_PREFIX, src=None, update=False, jobs=4, github=GITHUB, log=print):
    """Build find_orb's `fo` into `prefix` and return the path of the binary.

    Args:
        prefix: install directory; gets bin/, lib/, include/ and share/findorb/data/.
        src: directory for the source checkouts (default `prefix/src`).
        update: `git pull` existing checkouts before building.
        jobs: parallel make jobs for find_orb itself.
        github: base URL of the repositories.
    """
    prefix = os.path.abspath(os.path.expanduser(prefix))
    src = os.path.abspath(os.path.expanduser(src or os.path.join(prefix, 'src')))
    for tool in ('git', 'make'):
        if shutil.which(tool) is None:
            raise RuntimeError(f'{tool} is needed to build find_orb')
    os.makedirs(src, exist_ok=True)
    os.makedirs(prefix, exist_ok=True)
    P = f'PREFIX={prefix}'
    with open(os.path.join(prefix, 'build.log'), 'w') as blog:
        for r in REPOS:
            d = os.path.join(src, r)
            if not os.path.isdir(os.path.join(d, '.git')):
                log(f'cloning {github}/{r}')
                _run(['git', 'clone', '--depth', '1', f'{github}/{r}.git', d], log=blog)
            elif update:
                log(f'updating {r}')
                _run(['git', 'pull', '--ff-only'], cwd=d, log=blog)
        # order as in find_orb's INSTALL.sh; `make install` of lunar/jpl_eph/sat_code puts their libraries and
        # headers under PREFIX, where find_orb's makefile looks for them
        steps = [('lunar', ['make', P], ['make', P, 'install']),
                 ('jpl_eph', ['make', P, 'libjpl.a'], ['make', P, 'install']),
                 ('lunar', ['make', P, 'integrat'], None),
                 ('sat_code', ['make', P], ['make', P, 'install'])]
        for r, build, inst in steps:
            log(f'building {r}')
            _run(build, cwd=os.path.join(src, r), log=blog)
            if inst:
                _run(inst, cwd=os.path.join(src, r), log=blog)
        fo_src = os.path.join(src, 'find_orb')
        log('building find_orb (fo)')
        _run(['make', f'-j{int(jobs)}', P, 'fo'], cwd=fo_src, log=blog)
        # `make install` would also build the curses program find_orb; copy fo and the data files ourselves
        files = _run(['make', '-s', P, '--eval=_hl_print: ; @echo $(INSTALL_FILES)', '_hl_print'],
                     cwd=fo_src).split()
        data = os.path.join(prefix, 'share', 'findorb', 'data')
        os.makedirs(data, exist_ok=True)
        for f in files:
            shutil.copy2(os.path.join(fo_src, f), data)
        os.makedirs(os.path.join(prefix, 'bin'), exist_ok=True)
        fo = os.path.join(prefix, 'bin', 'fo')
        shutil.copy2(os.path.join(fo_src, 'fo'), fo)
    log(f'installed {fo} (data files in {data})')
    return fo


def locate(fo=None, data=None, prefix=DEFAULT_PREFIX):
    """Find the `fo` binary and its data directory.

    `fo`: explicit path or command name; otherwise `prefix/bin/fo`, then `fo` on PATH. `data`: explicit data
    directory; otherwise `<fo>/../share/findorb/data`, then `~/.find_orb`. Returns (fo, data); raises
    FileNotFoundError with a hint to run `heliolinc3d-gpu find-orb install`.
    """
    hint = 'run `heliolinc3d-gpu find-orb install` (or pass --fo /path/to/fo)'
    cands = [fo] if fo else [os.path.join(os.path.expanduser(prefix), 'bin', 'fo'), 'fo']
    path = None
    for c in cands:
        p = shutil.which(os.path.expanduser(c))
        if p:
            path = os.path.abspath(p)
            break
    if path is None:
        raise FileNotFoundError(f'find_orb (fo) not found; {hint}')
    if data is None:
        for d in (os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(path))), 'share', 'findorb', 'data'),
                  os.path.expanduser(os.path.join('~', '.find_orb'))):
            if os.path.isfile(os.path.join(d, 'environ.def')):
                data = d
                break
    if data is None or not os.path.isfile(os.path.join(data, 'environ.def')):
        raise FileNotFoundError(f'find_orb data files (environ.def, ObsCodes.htm, ...) not found; {hint} '
                                'or pass --fo-data')
    return path, os.path.abspath(data)


def _worker_home(base, data, k, jpl_eph=None):
    """A HOME directory whose .find_orb is a fresh copy of the data files (fo looks there first)."""
    home = os.path.join(base, f'w{k}')
    cfg = os.path.join(home, '.find_orb')
    if not os.path.isdir(cfg):
        shutil.copytree(data, cfg)
    if jpl_eph:
        with open(os.path.join(cfg, 'environ.dat'), 'a') as f:
            f.write(f'\nJPL_FILENAME={os.path.abspath(os.path.expanduser(jpl_eph))}\n'
                    f'LINUX_JPL_FILENAME={os.path.abspath(os.path.expanduser(jpl_eph))}\n')
    return home


# ----------------------------------------------------------------------------------------------- parse

def state_arg(s):
    """`fo -v` argument for a linker state (heliocentric ecliptic J2000, au and au/day, epoch MJD TDB)."""
    return (f'JD{s.epoch + 2400000.5:.8f},{s.x:.13f},{s.y:.13f},{s.z:.13f},'
            f'{s.vx:.15f},{s.vy:.15f},{s.vz:.15f},TDB')


def parse_output(d, name, outlier_arcsec=None):
    """Read find_orb's `total.json` in directory `d`. Returns a dict of fo_* values.

    `fo_n_outliers` counts the observations, used or not, whose residual exceeds both `outlier_arcsec` and three
    times the observation's larger uncertainty (find_orb's `sigma_1`, `sigma_2`). find_orb's own
    rejection works in units of the ADES uncertainties, which are only ~0.01-0.05" for bright Rubin sources, so it
    also drops observations with residuals of a few hundredths of an arcsec; counting residuals is more robust.
    """
    outlier_arcsec = OUTLIER_ARCSEC if outlier_arcsec is None else outlier_arcsec
    out = {'fo_ok': False}
    try:
        with open(os.path.join(d, 'total.json')) as f:
            tot = json.load(f)['objects']
        obj = tot.get(name) or next(iter(tot.values()))
    except (OSError, ValueError, StopIteration, KeyError):
        return out
    el = obj.get('elements', {})
    obs = obj.get('observations', {})
    if 'a' not in el and 'e' not in el:
        return out
    g = lambda k: float(el[k]) if k in el and el[k] is not None else np.nan
    res = obs.get('residuals', [])
    used = np.array([r.get('incl', 1) != 0 for r in res], bool)
    # residuals dRA (times cos dec) and dDec are in arcsec
    dres = np.array([np.hypot(float(r.get('dRA', 0.0)), float(r.get('dDec', 0.0))) for r in res])
    sig = np.array([max(float(r.get('sigma_1', 0.0) or 0.0), float(r.get('sigma_2', 0.0) or 0.0)) for r in res])
    out.update(fo_ok=True, fo_a=g('a'), fo_e=g('e'), fo_i=g('i'), fo_q=g('q'), fo_H=g('H'),
               fo_a_sigma=g('a sigma'), fo_e_sigma=g('e sigma'), fo_i_sigma=g('i sigma'),
               fo_epoch_jd=g('epoch'), fo_rms=g('rms_residual'), fo_wrms=g('weighted_rms_residual'),
               fo_used=int(obs.get('used', len(used))), fo_count=int(obs.get('count', len(res))),
               fo_max_resid=float(dres[used].max()) if used.any() else np.nan,
               fo_n_outliers=int(((dres > outlier_arcsec) & (dres > OUTLIER_NSIGMA * sig)).sum()),
               fo_arc_days=float(obs.get('latest_used', np.nan)) - float(obs.get('earliest_used', np.nan)),
               fo_p_neo=g('p_NEO'), fo_moid_earth=float(el.get('MOIDs', {}).get('Earth', np.nan)))
    return out


# ----------------------------------------------------------------------------------------------- fit

def _needs_retry(r, retry_rms, retry_outliers):
    return (not r['fo_ok'] or not r['fo_rms'] <= retry_rms
            or not (r['fo_count'] > 0 and r['fo_n_outliers'] / r['fo_count'] <= retry_outliers))


def _better(q, r):
    """Whether fit q beats fit r: an orbit at all, then fewer outliers, then a lower RMS."""
    if not q['fo_ok']:
        return False
    if not r['fo_ok']:
        return True
    return (q['fo_n_outliers'], q['fo_rms']) < (r['fo_n_outliers'], r['fo_rms'])


def fit(det, linkages, outdir, fo=None, data=None, workers=None, timeout=300, ids_column='obsIds', prefix='HL',
        start=0, jpl_eph=None, keep_work=False, log=print, progress=None, outlier_arcsec=OUTLIER_ARCSEC,
        retry_rms=RETRY_RMS, retry_outliers=RETRY_OUTLIERS):
    """Fit every linkage with find_orb, in parallel.

    Writes `outdir/obs/<trkSub>.psv`, `outdir/run_find_orb.sh` (to redo single fits by hand), `outdir/out/<trkSub>/`
    (find_orb's output files) and `outdir/find_orb.csv`. Linkages whose `out/<trkSub>/total.json` already exists are
    not fitted again (delete `out/` to refit). Each fit starts from the linker's state. When that gives no orbit,
    an RMS above `retry_rms` arcsec or more than a fraction `retry_outliers` of outliers, find_orb fits again from
    its own initial orbit (in `out/<trkSub>/restart/`) and the better fit (fewer outliers, then lower RMS) is kept
    (`fo_start`). Starting from the linker's state, find_orb sometimes discards half of a short, densely observed
    arc as blunders and converges on the rest; its own start then usually fits every observation. Returns the table (see the module docstring), in linkage order.
    """
    fo, data = locate(fo, data)
    L = linkages.reset_index(drop=True)
    names = write_find_orb(outdir, det, L, ids_column, prefix, start, fo=fo)
    workers = int(workers or min(8, os.cpu_count() or 1))
    base = tempfile.mkdtemp(prefix='fo_homes_', dir=outdir)
    homes = [_worker_home(base, data, k, jpl_eph) for k in range(workers)]
    free = list(homes)
    t0 = time.time()

    def one(k):
        name = names[k]
        d = os.path.join(outdir, 'out', name)
        if os.path.isfile(os.path.join(d, 'total.json')):
            r = parse_output(d, name, outlier_arcsec)
            if r['fo_ok']:
                rr = parse_output(os.path.join(d, 'restart'), name, outlier_arcsec)
                r['fo_start'] = 'linker'
                if _better(rr, r):
                    r = dict(rr, fo_start='find_orb')
                return k, r
        os.makedirs(d, exist_ok=True)
        home = free.pop()
        err = ''
        try:
            env = dict(os.environ, HOME=home)
            obs = os.path.abspath(os.path.join(outdir, 'obs', f'{name}.psv'))
            r = None
            # first from the linker's state; if that fails or ends with a large RMS (find_orb sometimes keeps a
            # start state it cannot improve, "No sigmas"), again with find_orb's own initial orbit
            for start_from, extra in (('linker', [f'-v{state_arg(L.iloc[k])}']), ('find_orb', [])):
                if start_from == 'find_orb' and r is not None and not _needs_retry(r, retry_rms, retry_outliers):
                    break
                dd = d if start_from == 'linker' else os.path.join(d, 'restart')
                os.makedirs(dd, exist_ok=True)
                try:
                    with open(os.path.join(dd, 'fo.log'), 'w') as flog:
                        subprocess.run([fo, obs, '-O', os.path.abspath(dd), *extra], cwd=dd, env=env, stdout=flog,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout)
                except subprocess.TimeoutExpired:
                    err = f'timeout after {timeout} s'
                q = parse_output(dd, name, outlier_arcsec)
                q['fo_start'] = start_from
                if r is None or _better(q, r):
                    r = q
        finally:
            free.append(home)
        if not r['fo_ok']:
            r['fo_error'] = err or 'no orbit (see fo.log)'
        return k, r

    rows = [None] * len(L)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, k) for k in range(len(L))]
        for n, f in enumerate(as_completed(futs)):
            k, r = f.result()
            rows[k] = r
            if progress:
                progress(n + 1, len(L))
    if not keep_work:
        shutil.rmtree(base, ignore_errors=True)
    tab = pd.DataFrame([{'trkSub': n, **(r or {'fo_ok': False})} for n, r in zip(names, rows)])
    for c in ('fo_error',):
        if c not in tab:
            tab[c] = ''
        tab[c] = ades.text(tab[c])
    tab.to_csv(os.path.join(outdir, 'find_orb.csv'), index=False)
    log(f'find_orb: {int(tab.fo_ok.sum())}/{len(tab)} linkages fitted with {workers} workers in '
        f'{time.time() - t0:.0f} s')
    return tab


def judge(tab, max_rms=MAX_RMS, max_outliers=MAX_OUTLIERS, max_e=MAX_E):
    """Add `fo_pass` and `fo_reason` (empty when passed; else the failed criteria, comma-separated).

    Criteria: find_orb produced an orbit; `fo_rms` <= `max_rms` arcsec; at most a fraction `max_outliers` of the
    observations has a residual above the outlier limit (`fo_n_outliers / fo_count`); `fo_e` - 3 `fo_e_sigma` <
    `max_e` (None: no eccentricity cut), i.e. the orbit is not significantly unbound. On 2-day arcs of distant
    objects find_orb often ends with e > 1 and an e sigma of several units; such fits pass.
    """
    t = tab.copy()
    reasons = []
    for _, r in t.iterrows():
        why = []
        if not r.get('fo_ok', False):
            why.append('no_orbit')
        else:
            if not (r.fo_rms <= max_rms):
                why.append(f'rms>{max_rms:g}')
            if not (r.fo_count > 0 and r.fo_n_outliers / r.fo_count <= max_outliers):
                why.append(f'outliers>{max_outliers:g}')
            # unbound only if significantly so: on 2-day arcs of distant objects e is often unconstrained
            e_lo = r.fo_e - E_NSIGMA * (r.fo_e_sigma if np.isfinite(r.get('fo_e_sigma', np.nan)) else 0.0)
            if max_e is not None and not (e_lo < max_e):
                why.append(f'e>={max_e:g}')
        reasons.append(','.join(why))
    t['fo_reason'] = reasons
    t['fo_pass'] = t.fo_reason == ''
    return t
