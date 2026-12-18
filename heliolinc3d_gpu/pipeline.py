"""From Rubin PPDB tables to known and new objects in one command: `heliolinc3d-gpu pipeline`.

Steps, each writing into the output directory and skipped on a re-run when its output exists (`--force` redoes all,
`--redo STEP` one step and the steps after it):

1. **ppdb** (`ppdb.convert_files`): PPDB DiaSource tables (CSV or parquet) -> `detections.parquet` with times in TDB
   and Rubin's heliocentric position, converting input files on `--ppdb-workers` (default 8) processes. Extra
   options go in `--ppdb-args`.
2. **link** (`heliolinc3d-gpu link`) -> `linkages.parquet`. Extra options go in `--link-args` (default
   `--window-nights 14`, the rolling windows used for multi-week PPDB data). The static-source cut
   (`--min-motion 0.05` "/h) is on by default as in `link`.
3. **find_orb** (`findorb.fit`): every linkage with `chi2_red < --chi2-max` is fitted by find_orb from the linker's
   state (or from find_orb's own initial orbit when that fails); `findorb.judge` accepts a fit when its RMS is at
   most `--max-rms` (0.3"), at most `--max-outliers` (10 %) of the observations have residuals above
   `--outlier-arcsec` (0.5") and above 3 sigma, and (unless `--allow-unbound`) the orbit is not significantly
   unbound (e - 3 sigma_e < 1). Finished fits are reused on re-runs. find_orb is built automatically (`findorb.install`) if it is not found.
4. **identify**: known objects from the PPDB Solar System labels when the detections carry them (column `obj`,
   from `ppdb --truth` or a joined ssObject table; a label must cover `--label-fraction` of a linkage), and from
   JPL's sb_ident (`identify.identify`) for the linkages without a label (`--jpl-all`: for all). sb_ident is
   queried for a few covering exposures, about a minute each for a Rubin field; it needs access to
   ssd-api.jpl.nasa.gov, and answers are cached in `cache/`.
5. **classify** -> `report.csv` (every fitted linkage), `known.csv`, `new.csv`, `rejected.csv`, `new.psv` (ADES PSV
   of the new candidates, trkSubs as in `find_orb/`) and `summary.json`.

| class | meaning |
| --- | --- |
| `known` | identified with a catalogued object (JPL or PPDB label) and find_orb's fit passes |
| `known_bad_fit` | identified, but find_orb's fit fails (look for mixed or partly wrong linkages) |
| `new` | not identified, find_orb's fit passes: candidate new object |
| `uncertain` | matched a known object in some but not all checked exposures, or several objects |
| `rejected` | not identified and find_orb's fit fails (see `fo_reason`) |

`new` objects are candidates: they still need the MPC's checks (`heliolinc3d-gpu submit` applies Rubin's SARC
rules and writes ssp-vet compatible batches).
"""
import json
import os
import shlex
import time

import numpy as np
import pandas as pd

from . import __version__, ades, findorb

STEPS = ('ppdb', 'link', 'find_orb', 'identify', 'classify')
DEFAULT_LINK_ARGS = '--window-nights 14'


def ppdb_labels(det, linkages, ids_column='obsIds', min_fraction=0.9, column='obj'):
    """Majority PPDB label per linkage: (label or '', fraction of the linkage's detections carrying it).

    Labels that are empty, NaN or start with 'FD'/'NS' (false detections in synthetic data) do not count.
    A label is returned only if it covers at least `min_fraction` of the detections.
    """
    if column not in det:
        return [''] * len(linkages), [np.nan] * len(linkages)
    lab = pd.Series(det[column].astype(object).values, index=det.obsId.values)
    lab = lab[~lab.index.duplicated()]
    names, fracs = [], []
    for ids in linkages[ids_column]:
        v = lab.reindex(np.asarray(ids)).dropna().astype(str)
        v = v[(v != '') & (v.str.lower() != 'nan') & ~v.str.startswith(('FD', 'NS'))]
        if not len(v):
            names.append(''); fracs.append(0.0)
            continue
        top = v.value_counts()
        f = top.iloc[0] / len(ids)
        names.append(top.index[0] if f >= min_fraction else '')
        fracs.append(float(f))
    return names, fracs


def classify(rep):
    """Add `class` from `known`, `known_uncertain` and `fo_pass` (see the module docstring)."""
    cls = np.where(rep.known, np.where(rep.fo_pass, 'known', 'known_bad_fit'),
                   np.where(rep.known_uncertain, 'uncertain', np.where(rep.fo_pass, 'new', 'rejected')))
    rep = rep.copy()
    rep['class'] = cls
    return rep


def _signature(L, names):
    """Fingerprint of the fitted linkages (detections and trkSubs), to know when earlier fits can be reused."""
    import hashlib
    h = hashlib.sha1()
    for n, ids in zip(names, L.obsIds):
        h.update(f'{n}:{" ".join(map(str, ids))};'.encode())
    return h.hexdigest()


def _empty(out, n_all, a, times, t0, log):
    """No linkage to fit (none found, or none below --chi2-max): empty report files and a summary, no find_orb."""
    cols = ['trkSub', 'class', 'known_name', 'known_source', 'n_obs', 'n_nights', 'chi2_red', 'obsIds']
    rep = pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
    rep.to_csv(os.path.join(out, 'report.csv'), index=False)
    for k in ('known', 'new', 'rejected'):
        rep[cols[:-1]].to_csv(os.path.join(out, f'{k}.csv'), index=False)
    summ = {'version': __version__, 'linkages': n_all, 'fitted': 0, 'chi2_max': a.chi2_max,
            'classes': {k: 0 for k in ('known', 'new', 'known_bad_fit', 'uncertain', 'rejected')}, 'fo_reasons': {},
            'seconds': {k: round(v, 1) for k, v in times.items()}}
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    log(f'no linkages to fit; wrote empty {out}/report.csv, known.csv, new.csv, rejected.csv and summary.json '
        f'({time.time() - t0:.0f} s)')
    return rep, summ


def _done(path, step, redo):
    return os.path.exists(path) and step not in redo


def run(a, log=print, fetch=None):
    """Run the pipeline for parsed command-line arguments `a` (see `heliolinc3d-gpu pipeline -h`).

    `fetch` replaces the HTTP call to JPL (tests). Returns (report DataFrame, summary dict)."""
    from .cli import build_parser, read_table, read_result, write_result
    out = a.output
    os.makedirs(out, exist_ok=True)
    redo = set(STEPS) if a.force else set()
    if a.redo:
        redo |= set(STEPS[STEPS.index(a.redo):])
    times = {}
    t0 = time.time()

    # 1. PPDB -> detections
    det_path = os.path.join(out, 'detections.parquet')
    if a.detections:
        det_path = a.detections
        log(f'[ppdb] using linker input {det_path}')
    elif _done(det_path, 'ppdb', redo):
        log(f'[ppdb] {det_path} exists, skipped')
    else:
        log(f'[ppdb] converting {len(a.inputs)} input(s)')
        pa = build_parser().parse_args(['ppdb', *a.inputs, '-o', det_path, '--workers', str(a.ppdb_workers),
                                        *shlex.split(a.ppdb_args or '')])
        pa.func(pa)
        redo |= set(STEPS[1:])
    times['ppdb'] = time.time() - t0

    # 2. link
    link_path = os.path.join(out, 'linkages.parquet')
    t = time.time()
    if _done(link_path, 'link', redo):
        log(f'[link] {link_path} exists, skipped')
    else:
        argv = ['link', det_path, '-o', link_path, *shlex.split(a.link_args)]
        log(f'[link] heliolinc3d-gpu {" ".join(shlex.quote(x) for x in argv)}')
        la = build_parser().parse_args(argv)
        la.func(la)
        redo |= set(STEPS[2:])
    times['link'] = time.time() - t

    det = read_table(det_path)
    L = read_result(link_path, id_dtype=det.obsId.to_numpy().dtype)
    n_all = len(L)
    if a.chi2_max is not None and len(L):
        L = L[L.chi2_red < a.chi2_max].reset_index(drop=True)
    log(f'{n_all} linkages, {len(L)} with chi2_red < {a.chi2_max}')
    names = [ades.trksub(a.trksub_prefix, a.trksub_start + k) for k in range(len(L))]
    if not len(L):
        return _empty(out, n_all, a, times, t0, log)

    # 3. find_orb. Finished fits in find_orb/out/ are reused while the linkages and trkSubs stay the same.
    fo_dir = os.path.join(out, 'find_orb')
    t = time.time()
    try:
        findorb.locate(a.fo, a.fo_data, a.fo_prefix)
    except FileNotFoundError:
        if a.no_install:
            raise
        log(f'[find_orb] not found; building it into {a.fo_prefix} (takes about a minute)')
        findorb.install(a.fo_prefix, log=lambda s: log(f'[find_orb]   {s}'))
    fo_bin, fo_data = findorb.locate(a.fo, a.fo_data, a.fo_prefix)
    sig = _signature(L, names)
    sig_path = os.path.join(fo_dir, 'linkages.sha1')
    old = open(sig_path).read().strip() if os.path.exists(sig_path) else None
    if os.path.isdir(os.path.join(fo_dir, 'out')) and ('find_orb' in redo or old != sig):
        import shutil
        shutil.rmtree(os.path.join(fo_dir, 'out'))
        redo |= {'identify', 'classify'}
    elif old == sig:
        log('[find_orb] reusing finished fits')
    os.makedirs(fo_dir, exist_ok=True)
    with open(sig_path, 'w') as f:
        f.write(sig + '\n')
    log(f'[find_orb] fitting {len(L)} linkages with {fo_bin}')
    fo = findorb.fit(det, L, fo_dir, fo_bin, fo_data, a.fo_workers, a.fo_timeout, 'obsIds', a.trksub_prefix,
                     a.trksub_start, a.jpl_eph, log=lambda s: log(f'[find_orb] {s}'), outlier_arcsec=a.outlier_arcsec)
    times['find_orb'] = time.time() - t
    fo = findorb.judge(fo, a.max_rms, a.max_outliers, None if a.allow_unbound else 1.0)

    # 4. identify
    id_csv = os.path.join(out, 'identification.csv')
    t = time.time()
    if _done(id_csv, 'identify', redo) and len(pd.read_csv(id_csv)) == len(L):
        log(f'[identify] {id_csv} exists, skipped')
        ident = pd.read_csv(id_csv, keep_default_na=False, na_values=[''], dtype={'known_number': str})
    else:
        ident = pd.DataFrame({'trkSub': names})
        lab, frac = ppdb_labels(det, L, 'obsIds', a.label_fraction)
        ident['ppdb_label'] = lab
        ident['ppdb_label_fraction'] = frac
        for c, v in (('jpl_known', False), ('jpl_name', ''), ('jpl_number', ''), ('jpl_designation', ''),
                     ('jpl_sep_arcsec', np.nan), ('jpl_V', np.nan), ('jpl_checked', 0), ('jpl_matched', 0),
                     ('jpl_conflict', False)):
            ident[c] = v
        # JPL only for linkages without a PPDB label (unless --jpl-all): sb_ident takes ~1 min per Rubin field
        ask = np.ones(len(L), bool) if a.jpl_all else (ident.ppdb_label.values == '')
        if not a.no_identify and ask.any():
            from . import identify
            prog = lambda i, n, v: log(f'[identify] JPL sb_ident exposure {i + 1}/{n} ({v})')
            log(f'[identify] {int(ask.sum())} linkages to check with JPL sb_ident')
            res, _ = identify.identify(det, L[ask].reset_index(drop=True), 'obsIds', a.mpc_code, a.radius,
                                       a.per_link, cache_dir=os.path.join(out, 'cache'), fetch=fetch, progress=prog)
            for c in ('known', 'known_name', 'known_number', 'known_designation', 'known_sep_arcsec', 'known_V',
                      'known_checked', 'known_matched', 'known_conflict'):
                col = 'jpl_known' if c == 'known' else 'jpl_' + c[6:]
                ident[col] = ident[col].astype(object)
                ident.loc[ask, col] = res[c].values
        ident.to_csv(id_csv, index=False)
        redo |= {'classify'}
    times['identify'] = time.time() - t

    # 5. classify
    keep = [c for c in ('n_obs', 'n_nights', 'chi2_red', 'motion_arcsec_h', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'epoch')
            if c in L]
    rep = pd.concat([pd.DataFrame({'trkSub': names}), L[keep].reset_index(drop=True),
                     fo.drop(columns='trkSub').reset_index(drop=True),
                     ident.drop(columns='trkSub').reset_index(drop=True)], axis=1)
    jpl = rep.jpl_known.astype(bool)
    lab = ades.text(rep.ppdb_label) != ''
    rep['known'] = jpl | lab
    rep['known_name'] = np.where(jpl, ades.text(rep.jpl_name), ades.text(rep.ppdb_label))
    rep['known_source'] = np.where(jpl & lab, 'jpl+ppdb', np.where(jpl, 'jpl', np.where(lab, 'ppdb', '')))
    rep['known_uncertain'] = ~rep.known & ((rep.jpl_matched.fillna(0) > 0) | rep.jpl_conflict.fillna(False).astype(bool))
    rep = classify(rep)
    rep['obsIds'] = [' '.join(map(str, ids)) for ids in L.obsIds]
    rep.to_csv(os.path.join(out, 'report.csv'), index=False)
    cols = ['trkSub', 'class', 'known_name', 'known_source', 'n_obs', 'n_nights', 'chi2_red', 'fo_a', 'fo_e', 'fo_i',
            'fo_e_sigma', 'fo_q', 'fo_H', 'fo_rms', 'fo_used', 'fo_count', 'fo_arc_days', 'fo_p_neo', 'fo_moid_earth', 'fo_reason']
    cols = [c for c in cols if c in rep]
    for k, sel in (('known', rep['class'].isin(['known', 'known_bad_fit'])), ('new', rep['class'] == 'new'),
                   ('rejected', rep['class'].isin(['rejected', 'uncertain']))):
        rep.loc[sel, cols].to_csv(os.path.join(out, f'{k}.csv'), index=False)
    new = np.flatnonzero((rep['class'] == 'new').values)
    if len(new):
        rows = ades.ades_rows(det, L, 'obsIds', a.trksub_prefix, a.trksub_start)
        rows = rows[rows.trkSub.isin(set(rep.trkSub.values[new]))]
        with open(os.path.join(out, 'new.psv'), 'w') as f:
            f.write('\n'.join(ades.header(a.submitter, a.institution) + ades.to_psv(rows)) + '\n')
    counts = rep['class'].value_counts().to_dict()
    summ = {'version': __version__, 'linkages': n_all, 'fitted': len(L), 'chi2_max': a.chi2_max,
            'classes': {k: int(counts.get(k, 0)) for k in ('known', 'new', 'known_bad_fit', 'uncertain', 'rejected')},
            'fo_reasons': {k: int(v) for k, v in rep.fo_reason[rep.fo_reason != ''].value_counts().items()},
            'criteria': {'max_rms_arcsec': a.max_rms, 'outlier_arcsec': a.outlier_arcsec,
                         'max_outliers': a.max_outliers, 'bound_only': not a.allow_unbound,
                         'identify_radius_arcsec': a.radius, 'jpl': not a.no_identify},
            'seconds': {k: round(v, 1) for k, v in times.items()}}
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    log(f'[classify] ' + ', '.join(f'{k} {v}' for k, v in summ['classes'].items()))
    log(f'wrote {out}/report.csv, known.csv, new.csv, rejected.csv{", new.psv" if len(new) else ""} and '
        f'summary.json ({time.time() - t0:.0f} s)')
    return rep, summ


def add_arguments(q):
    q.add_argument('inputs', nargs='*', help='PPDB tables: CSV or parquet files, or parquet dataset directories')
    q.add_argument('-o', '--output', default='pipeline', help='output directory')
    q.add_argument('--detections', default=None,
                   help='use this linker input (from heliolinc3d-gpu ppdb) instead of converting INPUTS')
    q.add_argument('--ppdb-args', default='', help='extra options for heliolinc3d-gpu ppdb, as one string')
    q.add_argument('--ppdb-workers', type=int, default=8,
                   help='processes converting PPDB input files in parallel (ppdb --workers; "--workers N" in '
                        '--ppdb-args takes precedence)')
    q.add_argument('--link-args', default=DEFAULT_LINK_ARGS,
                   help='options for heliolinc3d-gpu link, as one string (e.g. "--window-nights 14 --device gpu")')
    q.add_argument('--chi2-max', type=float, default=1.6, help='fit and report only linkages with chi2_red below this')
    g = q.add_argument_group('find_orb')
    g.add_argument('--fo', default=None, help='find_orb fo binary; default: FO_PREFIX/bin/fo, then fo on PATH')
    g.add_argument('--fo-data', default=None, help="find_orb data directory; default: next to fo, then ~/.find_orb")
    g.add_argument('--fo-prefix', default=findorb.DEFAULT_PREFIX, help='where find_orb is installed if missing')
    g.add_argument('--no-install', action='store_true', help='fail instead of building find_orb when it is missing')
    g.add_argument('--fo-workers', type=int, default=None, help='parallel find_orb runs (default: CPUs, at most 8)')
    g.add_argument('--fo-timeout', type=float, default=300, help='seconds per find_orb run')
    g.add_argument('--jpl-eph', default=None, help='JPL DE ephemeris file for find_orb (e.g. linux_p1550p2650.440)')
    g.add_argument('--max-rms', type=float, default=findorb.MAX_RMS, help='largest find_orb RMS residual [arcsec]')
    g.add_argument('--outlier-arcsec', type=float, default=findorb.OUTLIER_ARCSEC,
                   help='residual above which an observation counts as an outlier [arcsec] (if also above 3 sigma)')
    g.add_argument('--max-outliers', type=float, default=findorb.MAX_OUTLIERS,
                   help='largest fraction of outliers in an accepted fit')
    g.add_argument('--allow-unbound', action='store_true', help='accept significantly unbound fits (e - 3 sigma_e >= 1)')
    g = q.add_argument_group('identification')
    g.add_argument('--no-identify', action='store_true', help='no JPL sb_ident look-up (PPDB labels only)')
    g.add_argument('--jpl-all', action='store_true',
                   help='check every linkage with JPL, also those already identified by a PPDB label')
    g.add_argument('--radius', type=float, default=2.0, help='identification radius [arcsec]')
    g.add_argument('--per-link', type=int, default=1, help='exposures per linkage checked against JPL')
    g.add_argument('--mpc-code', default='X05', help='observatory code of the detections')
    g.add_argument('--label-fraction', type=float, default=0.9,
                   help='a PPDB label identifies a linkage if it covers at least this fraction of its detections')
    g = q.add_argument_group('output')
    g.add_argument('--trksub-prefix', default='HL', help='trkSub prefix of the linkages')
    g.add_argument('--trksub-start', type=int, default=0, help='first trkSub number')
    g.add_argument('--submitter', default='HelioLinC3D_GPU user', help='ADES submitter name in new.psv')
    g.add_argument('--institution', default='unknown', help='ADES institution in new.psv')
    g = q.add_argument_group('re-running')
    g.add_argument('--force', action='store_true', help='redo every step')
    g.add_argument('--redo', choices=STEPS, default=None, help='redo this step and the ones after it')


def cmd(a):
    if not a.inputs and not a.detections:
        raise SystemExit('give PPDB INPUTS or --detections')
    run(a)
