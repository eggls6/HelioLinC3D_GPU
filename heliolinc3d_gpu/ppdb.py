"""Convert Rubin PPDB tables (DiaSource, or DiaSource joined with ssObject/MPC data) into HelioLinC input.

The PPDB gives detections with `midpointMjdTai`, `ra`, `dec` [deg] and their uncertainties, but no observer
position. This module adds everything `HelioLinC` needs:

- `time`: exposure midpoint converted from TAI to TDB,
- `x_obs, y_obs, z_obs`: heliocentric ecliptic J2000 position of Rubin Observatory at `time` [au], from astropy,
- `night`: the Rubin observing day (`dayObs`, the date in UTC-12h), so a night never splits at midnight in Chile,
- `sigma_arcsec`: from `raErr`/`decErr`, with a systematic floor added in quadrature,
- `obsId`: the MPC `obsid` when present, otherwise `diaSourceId`,
- `obj`: truth label from `designation` (or `ssObjectId`) when present, for `heliolinc3d-gpu evaluate`.

It also removes detections that cannot be real moving objects (negative difference-image sources, withdrawn
sources, centroid failures, saturated or cosmic-ray centres), and optionally applies SNR, reliability and dipole
cuts, and a static-source filter (`static_sources`: sources seen at one position on several nights).

Usage, from the command line::

    heliolinc3d-gpu ppdb diasources.csv -o detections.parquet --min-reliability 0.5
    python ppdb.py diasources.parquet -o detections.parquet      # the file also works stand-alone

Needs `astropy` (`pip install astropy`); `pyarrow` for parquet files.
"""
import argparse
import glob
import sys
import time as _time

import numpy as np
import pandas as pd

OBLIQUITY_J2000_ARCSEC = 84381.448
#: Rubin Observatory (Simonyi Survey Telescope): east longitude [deg], latitude [deg], height [m]
RUBIN_SITE = (-70.749417, -30.244639, 2663.0)

#: boolean PPDB flags that mark a centroid we should not use for astrometry
FLAG_COLUMNS = ('centroid_flag', 'glint_trail', 'pixelFlags_saturatedCenter', 'pixelFlags_crCenter',
                'pixelFlags_nodataCenter', 'pixelFlags_offimage', 'pixelFlags_bad')

#: optional per-detection columns copied to the output when present
DEFAULT_KEEP = ('diaSourceId', 'visit', 'detector', 'band', 'psfMag', 'psfMagErr', 'snr', 'reliability',
                'trailLength', 'ssObjectId', 'diaObjectId', 'midpointMjdTai', 'raErr', 'decErr', 'ra_dec_Cov')

_ID_COLUMNS = ('diaSourceId', 'ssObjectId', 'diaObjectId', 'visit')
#: id columns where 0 means "not associated" (DP2 and the PPDB write 0 instead of NULL)
_ZERO_IS_NONE = ('ssObjectId', 'diaObjectId')

_NEEDED = {'midpointMjdTai', 'ra', 'dec', 'raErr', 'decErr', 'ra_dec_Cov', 'obsid', 'obssubid', 'processing', 'diaSourceId', 'designation',
           'isNegative', 'isDipole', 'timeWithdrawnMjdTai', *FLAG_COLUMNS, *DEFAULT_KEEP}


# ----------------------------------------------------------------------------------------- observer

def observer_positions(mjd_tai, site=RUBIN_SITE, ephemeris='builtin'):
    """Heliocentric ecliptic J2000 positions [au] of a ground site at TAI times (MJD).

    Positions are computed once per distinct time (one per visit), so millions of detections are cheap.

    Args:
        mjd_tai: array of exposure-midpoint times, MJD TAI.
        site: (east longitude [deg], latitude [deg], height [m]).
        ephemeris: astropy solar-system ephemeris: 'builtin' (ERFA, ~10 km) or e.g. 'de440' (downloads a kernel).

    Returns:
        (n, 3) float64 array.
    """
    import astropy.units as u
    from astropy.coordinates import EarthLocation, get_body_barycentric, solar_system_ephemeris
    from astropy.time import Time

    mjd_tai = np.asarray(mjd_tai, dtype=float)
    ut, inv = np.unique(mjd_tai, return_inverse=True)
    t = Time(ut, format='mjd', scale='tai')
    loc = EarthLocation.from_geodetic(site[0]*u.deg, site[1]*u.deg, site[2]*u.m)
    with solar_system_ephemeris.set(ephemeris):
        helio = (get_body_barycentric('earth', t) - get_body_barycentric('sun', t)).xyz.to(u.au).value.T
    geo = loc.get_gcrs(t).cartesian.xyz.to(u.au).value.T          # geocentre -> site, GCRS (ICRF-aligned)
    x = helio + geo
    eps = np.radians(OBLIQUITY_J2000_ARCSEC/3600)
    ce, se = np.cos(eps), np.sin(eps)
    ecl = np.stack([x[:, 0], ce*x[:, 1] + se*x[:, 2], -se*x[:, 1] + ce*x[:, 2]], axis=1)
    return ecl[inv.ravel()]


def tai_to_tdb(mjd_tai):
    """MJD TAI -> MJD TDB (TT = TAI + 32.184 s, plus the periodic TDB-TT term)."""
    from astropy.time import Time
    return Time(np.asarray(mjd_tai, dtype=float), format='mjd', scale='tai').tdb.mjd


def day_obs(mjd_tai):
    """Rubin observing day as an integer MJD: the calendar date in UTC-12h (TAI-UTC is ignored)."""
    return np.floor(np.asarray(mjd_tai, dtype=float) - 0.5).astype(np.int64)


# ------------------------------------------------------------------------------------------ convert

def _as_int(s):
    """Integer id column (int64, or nullable Int64 with gaps) from text or numbers; float if not exact integers."""
    if s.dtype.kind in 'iu' or str(s.dtype) == 'Int64':
        return s
    if s.dtype.kind == 'f':
        ok = s.dropna()
        return s.astype('Int64') if (ok.abs() <= 2**53).all() and (ok == np.round(ok)).all() else s
    txt = s.astype('string').str.strip()
    na = txt.isna().to_numpy()
    if txt[~na].str.fullmatch(r'-?\d+').all():
        v = txt.fillna('0').to_numpy(dtype=str).astype(np.int64)       # exact for 19-digit ids
        return pd.Series(v, index=s.index) if not na.any() else pd.Series(pd.arrays.IntegerArray(v, na), index=s.index)
    return s                                                            # not exact integers: keep as given


def _id_or_none(s):
    """Integer id column; for ssObjectId/diaObjectId, 0 (not associated) becomes missing."""
    v = _as_int(s)
    if s.name in _ZERO_IS_NONE and (v.dtype.kind in 'iu' or str(v.dtype) == 'Int64') and (v == 0).any():
        v = v.astype('Int64').mask(v == 0)
    return v


def static_sources(det, min_nights=2, match='auto', radius_arcsec=1.0):
    """Detections of sources seen on at least `min_nights` different nights at the same place.

    A moving object does not come back to the same position on another night, so these are variable stars,
    transients and artifacts. match='id' groups detections by `diaObjectId` (Rubin's own association, ~1");
    match='position' counts the nights with a detection within `radius_arcsec` of each detection (any data);
    'auto' uses `diaObjectId` when the column is present and filled, else positions. Detections without a
    diaObjectId (e.g. those associated with a known Solar System object) are never static under match='id'.

    Returns a boolean array, True for static detections.
    """
    n = len(det)
    night = det.night.values.astype(np.int64)
    if match == 'auto':
        match = 'id' if 'diaObjectId' in det and det.diaObjectId.notna().any() else 'position'
    if match == 'id':
        oid = pd.array(det.diaObjectId, dtype='Int64')
        has = ~np.asarray(oid.isna())
        g = pd.DataFrame({'o': np.asarray(oid[has], dtype=np.int64), 'n': night[has]}).drop_duplicates()
        nn = g.groupby('o').size()
        static = np.zeros(n, bool)
        static[has] = pd.Index(nn.index[nn >= min_nights]).get_indexer(np.asarray(oid[has], dtype=np.int64)) >= 0
        return static
    if match != 'position':
        raise ValueError(f'match must be auto, id or position, not {match!r}')
    import scipy.spatial as sc
    ra, dec = np.radians(det.RA.values.astype(float)), np.radians(det.DEC.values.astype(float))
    u = np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)], 1)
    p = sc.cKDTree(u).query_pairs(2*np.sin(np.radians(radius_arcsec/3600)/2), output_type='ndarray')
    p = p[night[p[:, 0]] != night[p[:, 1]]]
    # distinct nights per detection: its own plus those of its neighbours
    i = np.concatenate([np.arange(n), p[:, 0], p[:, 1]])
    k = np.concatenate([night, night[p[:, 1]], night[p[:, 0]]])
    g = pd.DataFrame({'i': i, 'k': k}).drop_duplicates()
    return np.bincount(g.i.values, minlength=n) >= min_nights


def _blank_to_na(s):
    """Text column with empty strings and 'nan'/'None' as missing (CSV and parquet writers differ here)."""
    t = s.astype('string').str.strip()
    return t.mask(t.isin(('', 'nan', 'NaN', 'None', '<NA>')))


def _true(s):
    """Boolean mask of a flag column that may hold NaN or strings; NaN counts as not set."""
    if s.dtype == bool:
        return s.values
    return s.astype(str).str.lower().isin(('true', '1', '1.0')).values


def convert(df, *, id_column='auto', min_snr=None, min_reliability=None, drop_negative=True, drop_dipoles=False,
            drop_flagged=True, sigma_floor=0.05, sigma_default=0.1, keep=DEFAULT_KEEP, site=RUBIN_SITE,
            ephemeris='builtin', product='AP-DS', stats=None):
    """Convert one PPDB DataFrame into a HelioLinC detection table.

    Args:
        df: PPDB rows with at least `midpointMjdTai`, `ra`, `dec`.
        id_column: column used as `obsId`; 'auto' takes `obsid` if present, else `diaSourceId`.
        min_snr: drop detections with `snr` below this (NaN passes).
        min_reliability: drop detections with `reliability` below this (NaN passes).
        drop_negative: drop negative difference-image sources (`isNegative`).
        drop_dipoles: drop dipoles (`isDipole`).
        drop_flagged: drop detections with any of `FLAG_COLUMNS` set.
        sigma_floor: systematic astrometric error [arcsec] added in quadrature to the PPDB error.
        sigma_default: `sigma_arcsec` where `raErr`/`decErr` are missing.
        keep: extra columns copied through when present.
        product: Rubin data product for the ADES `obsSubID` (LSST-<product>-<diaSourceId>), e.g. 'AP-DS' for
            prompt (PPDB/alert) DiaSources or 'DP2-DS'. An `obssubid` column in the input takes precedence.
        site: observatory (east longitude [deg], latitude [deg], height [m]); see `observer_positions`.
        ephemeris: astropy solar-system ephemeris; see `observer_positions`.
        stats: optional dict; the number of rows removed by each cut is added to it.

    Returns:
        DataFrame with obsId, time, RA, DEC, night, station, x_obs, y_obs, z_obs, sigma_arcsec (+ obj, extras).
    """
    stats = {} if stats is None else stats
    missing = {'midpointMjdTai', 'ra', 'dec'} - set(df.columns)
    if missing:
        raise ValueError(f'input lacks required PPDB columns {sorted(missing)}')
    if id_column == 'auto':
        id_column = 'obsid' if 'obsid' in df.columns else 'diaSourceId'
    if id_column not in df.columns:
        raise ValueError(f'id column {id_column!r} not in input; pass id_column=')

    def cut(mask, name):
        n = int(mask.sum())
        stats[name] = stats.get(name, 0) + n
        return ~mask

    keepm = np.ones(len(df), bool)
    keepm &= cut(df[['midpointMjdTai', 'ra', 'dec']].isna().any(axis=1).values | df[id_column].isna().values,
                 'missing time/ra/dec/id')
    if 'timeWithdrawnMjdTai' in df:
        keepm &= cut(df.timeWithdrawnMjdTai.notna().values, 'withdrawn')
    if drop_negative and 'isNegative' in df:
        keepm &= cut(_true(df.isNegative), 'negative')
    if drop_dipoles and 'isDipole' in df:
        keepm &= cut(_true(df.isDipole), 'dipole')
    if drop_flagged:
        flagged = np.zeros(len(df), bool)
        for c in FLAG_COLUMNS:
            if c in df:
                flagged |= _true(df[c])
        keepm &= cut(flagged, 'flagged')
    if min_snr is not None and 'snr' in df:
        keepm &= cut((df.snr < min_snr).values, f'snr<{min_snr}')
    if min_reliability is not None and 'reliability' in df:
        keepm &= cut((df.reliability < min_reliability).values, f'reliability<{min_reliability}')
    d = df[keepm]

    out = pd.DataFrame(index=d.index)
    ids = d[id_column]
    if id_column in _ID_COLUMNS:
        ids = _as_int(ids)
        if not (ids.dtype.kind in 'iu' or str(ids.dtype) == 'Int64'):
            raise ValueError(f'{id_column} values are not all exact integers in the input (e.g. written as 7.45e+17); '
                             'use id_column="obsid" or a parquet file')
    out['obsId'] = ids.values
    tai = d.midpointMjdTai.values.astype(float)
    out['time'] = tai_to_tdb(tai)
    out['RA'] = np.mod(d.ra.values.astype(float), 360.0)
    out['DEC'] = d.dec.values.astype(float)
    out['night'] = day_obs(tai)
    out['station'] = 0
    xyz = observer_positions(tai, site, ephemeris) if len(d) else np.zeros((0, 3))
    out['x_obs'], out['y_obs'], out['z_obs'] = xyz.T
    if {'raErr', 'decErr'} <= set(d.columns):
        # raErr is already an on-sky error (it does not grow as 1/cos(dec)), so no cos(dec) factor
        stat = 3600*np.sqrt(0.5*(d.raErr.values.astype(float)**2 + d.decErr.values.astype(float)**2))
        sig = np.sqrt(stat**2 + sigma_floor**2)
        out['sigma_arcsec'] = np.where(np.isfinite(sig), sig, sigma_default)
    else:
        out['sigma_arcsec'] = sigma_default
    if 'obssubid' in d:
        sub = d.obssubid.astype(str).str.strip()
        if 'processing' in d:   # bare ids get their data product, e.g. RFL-DS -> LSST-RFL-DS-<id>
            bare = ~sub.str.startswith('LSST-') & sub.str.fullmatch(r'\d+') & d.processing.notna()
            sub = sub.where(~bare, 'LSST-' + d.processing.astype(str) + '-' + sub)
        out['obsSubID'] = _blank_to_na(sub).values
    elif 'diaSourceId' in d and product:
        dsi = _as_int(d.diaSourceId)
        if dsi.dtype.kind in 'iu' or str(dsi.dtype) == 'Int64':
            out['obsSubID'] = [f'LSST-{product}-{v}' if v is not pd.NA else '' for v in dsi]
    if 'designation' in d:
        out['obj'] = _blank_to_na(d.designation).values
    elif 'ssObjectId' in d and id_column != 'ssObjectId':
        out['obj'] = _id_or_none(d.ssObjectId).values
    for c in keep:
        if c in d and c not in out and c != id_column:
            out[c] = (_id_or_none(d[c]) if c in _ID_COLUMNS else d[c]).values
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- io

PARQUET_EXT = ('.parquet', '.pq', '.parq')


def is_parquet(path):
    """True for a parquet file (by extension or magic bytes) or a directory holding a parquet dataset."""
    import os
    path = str(path)
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            if any(f.endswith(PARQUET_EXT) or (not f.startswith(('.', '_')) and _magic(os.path.join(root, f)))
                   for f in files):
                return True
        return False
    if path.endswith(PARQUET_EXT):
        return True
    return os.path.isfile(path) and _magic(path)


def _magic(path):
    try:
        with open(path, 'rb') as f:
            return f.read(4) == b'PAR1'
    except OSError:
        return False


def _canonical(names, want):
    """Map column names to the PPDB spelling in `want`, ignoring case (TAP and SQL exports often lower-case)."""
    lower = {w.lower(): w for w in want}
    return {n: lower[n.lower()] for n in names if n.lower() in lower}


def iter_tables(paths, chunksize=1_000_000, extra_columns=()):
    """Yield DataFrames from PPDB tables in chunks, reading only the needed columns.

    Each path can be a CSV file (.csv, .csv.gz, ...), a parquet file, or a directory holding a parquet dataset
    (for example hive-partitioned `detector=12/part-0.parquet`; partition columns are read too). Column names are
    matched without regard to case and renamed to the PPDB spelling.
    """
    for p in paths:
        yield from _iter_unit((str(p), None), chunksize, extra_columns)


def _iter_unit(unit, chunksize=1_000_000, extra_columns=()):
    """Chunks of one work unit `(path, files)`: a whole table if `files` is None, else those files of the
    parquet dataset directory `path` (with its hive partition columns)."""
    import os
    want = _NEEDED | set(extra_columns)
    p, files = unit
    if files is not None or is_parquet(p):
        import pyarrow.dataset as ds
        if files is not None:
            dset = ds.dataset(list(files), format='parquet', partitioning='hive', partition_base_dir=p)
        else:
            dset = ds.dataset(p, format='parquet', partitioning='hive' if os.path.isdir(p) else None)
        ren = _canonical(dset.schema.names, want)
        for b in dset.to_batches(columns=list(ren), batch_size=chunksize):
            if b.num_rows:
                yield b.to_pandas().rename(columns=ren)
    else:
        # 18-19 digit ids are read as text, so a float parse cannot silently round them
        head = pd.read_csv(p, nrows=0).columns
        ren = _canonical(head, want)
        ids = {c for c in ren if ren[c] in _ID_COLUMNS}
        for ch in pd.read_csv(p, usecols=list(ren), chunksize=chunksize, low_memory=False,
                              dtype=dict.fromkeys(ids, str)):
            yield ch.rename(columns=ren)


def work_units(paths):
    """Split inputs into independent work units for parallel conversion: one per file, and one per data file
    of a parquet dataset directory (for example one file per night). Order is the serial reading order."""
    import os
    units = []
    for p in map(str, paths):
        if os.path.isdir(p) and is_parquet(p):
            import pyarrow.dataset as ds
            files = ds.dataset(p, format='parquet', partitioning='hive').files
            units += [(p, (f,)) for f in files] if len(files) > 1 else [(p, None)]
        else:
            units.append((p, None))
    return units


def _convert_unit(unit, chunksize, kw):
    """Worker: convert one work unit; returns (detections or None, cut statistics, rows read)."""
    stats, parts, nin = {}, [], 0
    for ch in _iter_unit(unit, chunksize, kw.get('keep', DEFAULT_KEEP)):
        nin += len(ch)
        parts.append(convert(ch, stats=stats, **kw))
    if len({q.obsId.dtype.kind for q in parts}) > 1:
        for q in parts:
            q['obsId'] = q.obsId.astype(str)
    return (pd.concat(parts, ignore_index=True) if parts else None), stats, nin


def write_table(df, path):
    if str(path).endswith(PARQUET_EXT):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def known_mask(det):
    """Detections associated with a known Solar System object: `ssObjectId` set (not missing, not 0)."""
    if 'ssObjectId' not in det:
        raise ValueError('no ssObjectId column: cannot tell which detections belong to known objects')
    s = det['ssObjectId']
    if s.dtype.kind in 'iuf' or str(s.dtype) == 'Int64':
        return (s.notna() & (s.fillna(0) != 0)).to_numpy(bool)
    t = s.astype(str).str.strip()
    return (s.notna() & ~t.isin(['', '0', 'nan', 'None', '<NA>'])).to_numpy(bool)


def convert_files(paths, output, chunksize=1_000_000, verbose=True, truth=None, truth_radius=1.0,
                  static_nights=0, static_match='auto', static_radius=1.0, workers=1, drop_known=False, **kw):
    """Convert PPDB files into one HelioLinC detection file (.parquet recommended, or .csv).

    `truth`: optional list of PPDB Solar System tables used to label detections (`attach_truth`).
    `static_nights`: if > 0, drop static sources seen on this many nights or more (`static_sources` with
    `static_match` and `static_radius` [arcsec]), over all input files together.
    `drop_known`: drop detections already associated with a known Solar System object (`known_mask`).
    `workers`: processes converting input files in parallel (one per file, or per data file of a parquet dataset
    directory). Duplicate removal, sorting, the static filter and truth labels run once on the merged set, so
    the result is the same for any number of workers.
    """
    t0 = _time.time()
    stats, parts, nin = {}, [], 0
    units = work_units(paths)
    workers = max(1, min(int(workers or 1), len(units)))

    def add(res):
        nonlocal nin
        d, st, n = res
        nin += n
        for k, v in st.items():
            stats[k] = stats.get(k, 0) + v
        if d is not None:
            parts.append(d)

    if workers == 1:
        for ch in iter_tables(paths, chunksize, extra_columns=kw.get('keep', DEFAULT_KEEP)):
            nin += len(ch)
            parts.append(convert(ch, stats=stats, **kw))
            if verbose:
                print(f'  read {nin} rows', flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        if kw.get('ephemeris', 'builtin') != 'builtin':   # fetch a downloaded kernel once, not in every worker
            observer_positions([60000.0], kw.get('site', RUBIN_SITE), kw['ephemeris'])
        if verbose:
            print(f'  converting {len(units)} input file(s) with {workers} workers', flush=True)
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as ex:
            futs = [ex.submit(_convert_unit, u, chunksize, kw) for u in units]
            for i, f in enumerate(futs):          # in input order, so duplicates resolve as in a serial run
                add(f.result())
                if verbose:
                    print(f'  {i + 1}/{len(units)} files, read {nin} rows', flush=True)
    if len({q.obsId.dtype.kind for q in parts}) > 1:          # integer and text ids from different files
        for q in parts:
            q['obsId'] = q.obsId.astype(str)
    if not parts:
        raise ValueError(f'no rows read from {paths}')
    det = pd.concat(parts, ignore_index=True)
    dup = det.obsId.duplicated()
    stats['duplicate obsId'] = int(dup.sum())
    det = det[~dup].sort_values(['time', 'obsId']).reset_index(drop=True)
    if drop_known:
        kn = known_mask(det)
        stats['known (associated with an ssObjectId)'] = int(kn.sum())
        det = det[~kn].reset_index(drop=True)
    if static_nights and static_nights > 0:
        st = static_sources(det, static_nights, static_match, static_radius)
        stats[f'static (seen on >= {static_nights} nights)'] = int(st.sum())
        det = det[~st].reset_index(drop=True)
    for c in _ID_COLUMNS:   # nullable ints -> plain int64 when complete (parquet/CSV friendly)
        if c in det and str(det[c].dtype) == 'Int64' and det[c].notna().all():
            det[c] = det[c].astype(np.int64)
    if truth:
        det = attach_truth(det, truth, truth_radius, chunksize, verbose)
    write_table(det, output)
    if verbose:
        print(f'{nin} PPDB rows -> {len(det)} detections in {det.night.nunique()} nights, '
              f'{det.time.round(8).nunique()} exposures ({_time.time() - t0:.1f}s)')
        for k, v in stats.items():
            if v:
                print(f'  removed {v:>9d}  {k}')
        print(f'wrote {output}')
    return det


def attach_truth(det, truth_paths, radius_arcsec=1.0, chunksize=1_000_000, verbose=True):
    """Label detections with the known object they belong to, from PPDB Solar System tables.

    `truth_paths` are tables with `visit`, `ra`, `dec` and `designation` (or `ssObjectId`), such as a join of
    DiaSources with ssObject/MPC data. A detection gets the label of the truth row in the same visit within
    `radius_arcsec`; this works even where `diaSourceId` was stored in float notation and lost digits.
    Unmatched detections get no label (unknown or false). Adds or replaces the column `obj`.
    """
    from scipy.spatial import cKDTree
    if 'visit' not in det:
        raise ValueError('matching truth needs the visit column in the detections (keep it in `keep`)')
    tr = pd.concat(list(iter_tables(truth_paths, chunksize)), ignore_index=True)
    labcol = 'designation' if 'designation' in tr else 'ssObjectId'
    tr = tr.dropna(subset=['visit', 'ra', 'dec', labcol])
    tv, dv = _as_int(tr.visit).astype(str).values, det.visit.astype(str).values
    codes, _ = pd.factorize(np.concatenate([tv, dv]))

    def unit(ra, dec, code):          # unit vector plus a visit coordinate that keeps visits 10 apart
        ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
        return np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec), 10.0*code], axis=1)

    tree = cKDTree(unit(tr.ra, tr.dec, codes[:len(tv)]))
    dist, j = tree.query(unit(det.RA, det.DEC, codes[len(tv):]), distance_upper_bound=np.radians(radius_arcsec/3600))
    hit = np.isfinite(dist)
    lab = tr[labcol].astype(str).values
    det = det.copy()
    det['obj'] = pd.Series(np.where(hit, lab[np.minimum(j, len(lab) - 1)], None), index=det.index, dtype=object)
    if verbose:
        print(f'truth: {hit.sum()} of {len(det)} detections matched to {len(tr)} known-object rows '
              f'({det.obj.nunique()} objects)')
    return det


# --------------------------------------------------------------------------------------------- cli

def add_arguments(p):
    p.add_argument('inputs', nargs='+', help='PPDB tables: CSV (.csv, .csv.gz) or parquet files, or parquet dataset directories (globs allowed)')
    p.add_argument('-o', '--output', default='detections.parquet', help='output .parquet or .csv')
    p.add_argument('--id-column', default='auto', help='column used as obsId; auto: obsid if present, else diaSourceId')
    p.add_argument('--min-snr', type=float, default=None, help='drop detections with snr below this; no cut if unset')
    p.add_argument('--min-reliability', type=float, default=None,
                   help='drop detections with reliability below this; no cut if unset')
    p.add_argument('--keep-negative', action='store_true', help='keep negative difference-image sources')
    p.add_argument('--drop-dipoles', action='store_true', help='drop dipole sources')
    p.add_argument('--keep-flagged', action='store_true', help='keep sources with centroid/pixel flags set')
    p.add_argument('--sigma-floor', type=float, default=0.05,
                   help='systematic error added in quadrature [arcsec]; 0.05 gives chi2_red ~ 1 on Rubin PPDB data')
    p.add_argument('--sigma-default', type=float, default=0.1, help='sigma where raErr/decErr are missing [arcsec]')
    p.add_argument('--site', type=float, nargs=3, default=list(RUBIN_SITE), metavar=('LON', 'LAT', 'HEIGHT'),
                   help='observatory east longitude [deg], latitude [deg], height [m]')
    p.add_argument('--ephemeris', default='builtin', help="astropy ephemeris: builtin, or de440 (downloads a kernel)")
    p.add_argument('--product', default='AP-DS',
                   help='Rubin data product for the ADES obsSubID LSST-<product>-<diaSourceId>, e.g. DP2-DS')
    p.add_argument('--truth', nargs='+', default=None,
                   help='PPDB Solar System tables (visit, ra, dec, designation) that label detections as known '
                        'objects in a truth column obj, for findability and scoring')
    p.add_argument('--truth-radius', type=float, default=1.0, help='match radius for --truth [arcsec]')
    p.add_argument('--static-nights', type=int, default=0,
                   help='drop static sources seen at the same place on this many nights or more (2 is a good '
                        'choice for DP2); 0 keeps them')
    p.add_argument('--drop-known', action='store_true',
                   help='drop detections already associated with a known Solar System object (ssObjectId set); '
                        'known objects then no longer appear as linkages')
    p.add_argument('--static-match', choices=('auto', 'id', 'position'), default='auto',
                   help='how a static source is recognised: id = same diaObjectId, position = within '
                        '--static-radius; auto = id when diaObjectId is present')
    p.add_argument('--static-radius', type=float, default=1.0, help='match radius for --static-match position [arcsec]')
    p.add_argument('--chunksize', type=int, default=1_000_000, help='rows read at a time')
    p.add_argument('--workers', type=int, default=1,
                   help='processes converting input files in parallel (one per file, or per data file of a '
                        'parquet dataset directory); the output does not depend on it')


def run(a):
    expand = lambda pats: sorted({f for pat in pats for f in (glob.glob(pat) or [pat])})
    paths = expand(a.inputs)
    convert_files(paths, a.output, chunksize=a.chunksize, workers=a.workers, truth=expand(a.truth) if a.truth else None,
                  truth_radius=a.truth_radius, product=a.product, id_column=a.id_column, min_snr=a.min_snr,
                  min_reliability=a.min_reliability, drop_negative=not a.keep_negative,
                  drop_dipoles=a.drop_dipoles, drop_flagged=not a.keep_flagged, sigma_floor=a.sigma_floor,
                  sigma_default=a.sigma_default, site=tuple(a.site), ephemeris=a.ephemeris,
                  static_nights=a.static_nights, static_match=a.static_match, static_radius=a.static_radius,
                  drop_known=a.drop_known)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ppdb', description='Convert Rubin PPDB detections into HelioLinC input.',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_arguments(p)
    run(p.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
