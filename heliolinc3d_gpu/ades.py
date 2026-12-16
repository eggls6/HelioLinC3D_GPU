"""Write linkages of Rubin (X05) detections as ADES PSV (version 2022), following Rubin's SARC guidance.

The astrometry and photometry are Rubin's, copied from the catalogs as published; only the linkage is the
submitter's. Values that were not measured stay blank. Per the guidance:

- `obsTime`: exposure midpoint in UTC to the millisecond, from `midpointMjdTai` (TAI -> UTC with astropy),
- `rmsRA`, `rmsDec`: catalog errors in arcsec (`raErr` is already RA*cos(dec)) with a 0.01" floor in quadrature,
- `rmsCorr`: `ra_dec_Cov / (raErr * decErr)`,
- `mag`, `rmsMag`: PSF magnitude, and its error with a 0.01 mag floor in quadrature,
- `band`: Lu, Lg, Lr, Li, Lz, Ly; `astCat` Gaia3; `photCat` LSST2502,
- `obsSubID`: LSST-<product>-<source id>, from the PPDB converter.

This module only writes a file. Submitting it, and the SARC review, are up to the submitter.
"""
import numpy as np
import pandas as pd

from . import __version__

FLOOR_ARCSEC = 0.01
FLOOR_MAG = 0.01
BANDS = {b: 'L' + b for b in 'ugrizy'}
COLUMNS = ['trkSub', 'mode', 'stn', 'obsTime', 'ra', 'dec', 'rmsRA', 'rmsDec', 'rmsCorr', 'astCat', 'mag', 'rmsMag',
           'band', 'photCat', 'obsSubID']
ID_COLUMNS = ['permID', 'provID'] + COLUMNS[1:]
_B36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def text(s):
    """A column as strings with missing values as '' (also for float columns that are all NaN, where
    `fillna('')` is deprecated in pandas 3 and will raise in pandas 4)."""
    s = pd.Series(s)
    return s.astype(object).where(s.notna(), '').astype(str)


def trksub(prefix, k, width=8):
    """Tracklet id: `prefix` followed by k in base 36, zero-padded to `width` characters in total."""
    n = width - len(prefix)
    if n < 2:
        raise ValueError('trkSub prefix must leave at least 2 characters (max length 8)')
    s = ''
    while True:
        k, r = divmod(int(k), 36)
        s = _B36[r] + s
        if k == 0:
            break
    if len(s) > n:
        raise ValueError(f'too many linkages for prefix {prefix!r}')
    return prefix + s.rjust(n, '0')


def obs_time_utc(det):
    """ISO UTC exposure midpoints with milliseconds and a trailing Z."""
    from astropy.time import Time
    if 'midpointMjdTai' in det:
        t = Time(det.midpointMjdTai.values.astype(float), format='mjd', scale='tai')
    else:
        t = Time(det.time.values.astype(float), format='mjd', scale='tdb')
    return [s + 'Z' for s in t.utc.isot]           # isot has 3 decimals by default


def _fmt(x, nd):
    return '' if x is None or not np.isfinite(x) else f'{x:.{nd}f}'


def ades_rows(det, linkages, ids_column='submit_obsIds', prefix='HL', start=0, designations=None):
    """One ADES row per submitted detection. Returns a DataFrame with the ADES columns as strings.

    `designations`: optional per-linkage (permID, provID) pairs for identified objects. When given, rows carry
    `permID` and `provID` instead of `trkSub` (columns ID_COLUMNS)."""
    det = det.reset_index(drop=True)
    pos = pd.Index(det.obsId.values)
    parts = []
    desig = list(designations) if designations is not None else None
    for k, ids in enumerate(linkages[ids_column]):
        r = pos.get_indexer(np.asarray(ids))
        if len(r) == 0 or (r < 0).any():
            continue
        if desig is None:
            parts.append(pd.DataFrame({'row': r, 'trkSub': trksub(prefix, start + len(parts))}))
        else:
            perm, prov = desig[k]
            parts.append(pd.DataFrame({'row': r, 'permID': str(perm or ''), 'provID': str(prov or ''),
                                       'trkSub': f'{perm or prov}'}))
    if not parts:
        return pd.DataFrame(columns=COLUMNS if desig is None else ID_COLUMNS)
    m = pd.concat(parts, ignore_index=True)
    d = det.iloc[m.row.values].reset_index(drop=True)
    g = lambda c: d[c].values.astype(float) if c in d else np.full(len(d), np.nan)
    ra_err, dec_err = 3600*g('raErr'), 3600*g('decErr')
    rms_ra, rms_dec = np.hypot(ra_err, FLOOR_ARCSEC), np.hypot(dec_err, FLOOR_ARCSEC)
    corr = g('ra_dec_Cov')/(g('raErr')*g('decErr'))
    mag, mag_err = g('psfMag'), g('psfMagErr')
    out = pd.DataFrame({
        'trkSub': m.trkSub.values,
        'mode': 'CCD', 'stn': 'X05',
        'obsTime': obs_time_utc(d),
        'ra': [_fmt(x, 7) for x in (d.ra.values if 'ra' in d else d.RA.values)],
        'dec': [_fmt(x, 7) for x in (d.dec.values if 'dec' in d else d.DEC.values)],
        'rmsRA': [_fmt(x, 4) for x in rms_ra], 'rmsDec': [_fmt(x, 4) for x in rms_dec],
        'rmsCorr': [_fmt(x, 4) if abs(x) <= 1 else '' for x in np.nan_to_num(corr, nan=9.0)],
        'astCat': 'Gaia3',
        'mag': [_fmt(x, 3) for x in mag],
        'rmsMag': [_fmt(x, 4) if np.isfinite(y) else '' for x, y in zip(np.hypot(mag_err, FLOOR_MAG), mag)],
        'band': [BANDS.get(str(b), '') for b in (d.band.values if 'band' in d else [''] * len(d))],
        'photCat': 'LSST2502',
        'obsSubID': (d.obsSubID.astype('string').fillna('').replace({'nan': '', '<NA>': ''}).values
                     if 'obsSubID' in d else ''),
    })
    out.loc[out.mag == '', ['band', 'photCat', 'rmsMag']] = ''
    out = out.sort_values(['trkSub', 'obsTime'], kind='stable').reset_index(drop=True)
    if desig is not None:
        key = dict(zip(m.trkSub, zip(m.permID, m.provID)))
        out.insert(0, 'provID', [key[t][1] for t in out.trkSub])
        out.insert(0, 'permID', [key[t][0] for t in out.trkSub])
        out = out.drop(columns='trkSub')
    return out


def header(submitter, institution, measurers=(), funding=None, comment=None, software=None):
    """ADES PSV header for Rubin (X05) data, as in Rubin's SARC guidance."""
    if not submitter or not institution:
        raise ValueError('ADES needs the submitter name and institution')
    h = ['# version=2022',
         '# observatory', '! mpcCode X05', '! name Vera C. Rubin Observatory',
         '# submitter', f'! name {submitter}', f'! institution {institution}',
         '# observers', '! name Vera C. Rubin Observatory',
         '# measurers'] + [f'! name {m}' for m in (list(measurers) or [submitter])] + [
         '# telescope', '! design Modified Paul-Baker', '! aperture 8.4', '! detector CCD',
         '! name Simonyi Survey Telescope - LSSTCam',
         '# software', '! astrometry LSST Science Pipelines', '! photometry LSST Science Pipelines',
         f'! objectDetection {software or f"HelioLinC3D_GPU v{__version__}"}']
    if funding:
        h.append(f'# fundingSource {funding}')
    if comment:
        h += ['# comment', f'! line {comment}']
    return h


def to_psv(rows):
    """Pipe-separated lines with aligned columns (header left-aligned, values right-aligned)."""
    cols = ID_COLUMNS if 'permID' in rows else COLUMNS
    w = {c: max([len(c)] + [len(str(v)) for v in rows[c]]) for c in cols}
    lines = ['|'.join(c.ljust(w[c]) for c in cols)]
    for rec in rows[cols].itertuples(index=False):
        lines.append('|'.join(str(v).rjust(w[c]) for c, v in zip(cols, rec)))
    return lines


def write_ades(path, det, linkages, submitter, institution, measurers=(), funding=None, comment=None,
               prefix='HL', start=0, ids_column='submit_obsIds', software=None):
    """Write linkages as an ADES PSV file. Returns the ADES rows (DataFrame).

    Args:
        det: detections from the PPDB converter (keeps `midpointMjdTai`, `raErr`, `decErr`, `ra_dec_Cov`,
            `psfMag`, `psfMagErr`, `band`, `obsSubID`).
        linkages: output of `sarc.check_linkages` (uses `submit_obsIds`), or any table with an obsId-list column
            `ids_column` (e.g. `obsIds`).
        prefix: personal trkSub prefix; trkSubs are prefix + base-36 counter, 8 characters, so they must never be
            reused for a different object: continue numbering across batches with `start`, or change prefix.
    """
    rows = ades_rows(det, linkages, ids_column, prefix, start)
    lines = header(submitter, institution, measurers, funding, comment, software) + to_psv(rows)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return rows


# ------------------------------------------------------------------------------- batches and catalogue check

MAX_OBJECTS = 10_000
MAX_BYTES = 100_000_000
VET_TIME_S = 1.0
VET_ARCSEC = 0.1


def object_key(rows):
    """The object a row belongs to: trkSub, or permID / provID for identified objects."""
    if 'permID' in rows:
        return rows.permID.where(rows.permID != '', rows.provID).astype(str).values
    return rows.trkSub.astype(str).values


def verify_rows(rows, det, time_s=VET_TIME_S, arcsec=VET_ARCSEC, stn='X05'):
    """Check that every `stn` row matches a catalogue detection, the way Rubin's ssp-vet does: by `obsSubID`, or by
    time and position (within `time_s` and `arcsec`). Rows of other stations are not checked.

    Returns a DataFrame per checked row: `matched_by` ('obsSubID', 'time+position' or ''), `dt_s`, `dpos_arcsec`
    (offsets to the matched detection, or to the nearest one in time when unmatched) and `ok`.
    """
    from astropy.time import Time
    r = rows[rows.stn == stn].reset_index(drop=True)
    n = len(r)
    by = np.full(n, '', dtype=object)
    dts, dps, ok = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    if n:
        tcat = (Time(det.midpointMjdTai.values.astype(float), format='mjd', scale='tai') if 'midpointMjdTai' in det
                else Time(det.time.values.astype(float), format='mjd', scale='tdb')).utc.mjd
        rcat = (det.ra.values if 'ra' in det else det.RA.values).astype(float)
        dcat = (det.dec.values if 'dec' in det else det.DEC.values).astype(float)
        trow = Time([s.rstrip('Z') for s in r.obsTime], format='isot', scale='utc').mjd
        rra, rde = r.ra.astype(float).values, r.dec.astype(float).values

        def offsets(i, j):
            dt = (trow[i] - tcat[j]) * 86400.0
            dra = ((rra[i] - rcat[j] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(rde[i]))
            return dt, 3600.0 * np.hypot(dra, rde[i] - dcat[j])

        # by obsSubID
        j_sub = np.full(n, -1)
        if 'obsSubID' in det and 'obsSubID' in r:
            idx = pd.Index(det.obsSubID.astype(str).values)
            if idx.is_unique:
                sub = r.obsSubID.astype(str).values
                j_sub = idx.get_indexer(sub)
                j_sub[sub == ''] = -1
        i = np.where(j_sub >= 0)[0]
        if len(i):
            dts[i], dps[i] = offsets(i, j_sub[i])
            by[i], ok[i] = 'obsSubID', True
        # by time and position for the rest: catalogue detections within `arcsec` (k-d tree on unit vectors),
        # then the closest of those within `time_s`; unmatched rows get the offsets to the nearest detection
        rest = np.where(j_sub < 0)[0]
        if len(rest):
            from scipy.spatial import cKDTree
            unit = lambda ra, de: np.c_[np.cos(np.radians(de)) * np.cos(np.radians(ra)),
                                        np.cos(np.radians(de)) * np.sin(np.radians(ra)), np.sin(np.radians(de))]
            tree = cKDTree(unit(rcat, dcat))
            q = unit(rra[rest], rde[rest])
            chord = 2.0 * np.sin(np.radians(arcsec / 3600.0) / 2.0)
            cands = tree.query_ball_point(q, chord)
            ii = np.repeat(rest, [len(c) for c in cands])
            jj = np.fromiter((j for c in cands for j in c), dtype=np.int64, count=len(ii))
            if len(ii):
                dt, dp = offsets(ii, jj)
                good = np.abs(dt) <= time_s
                ii, dt, dp = ii[good], dt[good], dp[good]
                o = np.lexsort((dp, ii))
                ii, dt, dp = ii[o], dt[o], dp[o]
                first = np.r_[True, ii[1:] != ii[:-1]] if len(ii) else np.zeros(0, bool)
                k = ii[first]
                dts[k], dps[k], by[k], ok[k] = dt[first], dp[first], 'time+position', True
            miss = rest[~ok[rest]]
            if len(miss):
                _, j = tree.query(unit(rra[miss], rde[miss]), k=1)
                dts[miss], dps[miss] = offsets(miss, np.atleast_1d(j))
    res = pd.DataFrame({'row': rows.index[(rows.stn == stn).values], 'matched_by': by, 'dt_s': dts,
                        'dpos_arcsec': dps, 'ok': ok})
    return res


def split_batches(rows, header_lines, max_objects=MAX_OBJECTS, max_bytes=MAX_BYTES):
    """Split ADES rows into batches of whole objects, each with at most `max_objects` objects and at most
    `max_bytes` bytes as a PSV file (header included). Returns a list of row DataFrames."""
    if not len(rows):
        return []
    key = object_key(rows)
    hbytes = len(('\n'.join(header_lines) + '\n').encode())
    width = len(to_psv(rows.iloc[:1])[0].encode()) + 1          # aligned lines all have the header's length
    width = max(width, len(to_psv(rows)[0].encode()) + 1)       # widths of the whole table bound any batch
    batches, start, n_obj, size = [], 0, 0, hbytes + width
    change = np.r_[True, key[1:] != key[:-1]]                   # rows are grouped by object
    if len(set(key)) != int(change.sum()):
        raise ValueError('ADES rows must be grouped by object')
    bounds = list(np.where(change)[0]) + [len(rows)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        nb = (b - a) * width
        if n_obj and (n_obj + 1 > max_objects or size + nb > max_bytes):
            batches.append(rows.iloc[start:a])
            start, n_obj, size = a, 0, hbytes + width
        n_obj += 1
        size += nb
    batches.append(rows.iloc[start:])
    return [b.reset_index(drop=True) for b in batches]


def write_batches(path, rows, header_lines, det=None, max_objects=MAX_OBJECTS, max_bytes=MAX_BYTES, vet=True):
    """Write ADES rows as one or more PSV files: `path` itself if one batch suffices, else `<stem>_001.psv`, ...

    With `vet` (and `det`), every X05 row is first checked against the catalogue (`verify_rows`); if any fails,
    nothing is written and a ValueError lists the failing rows with their offsets, as ssp-vet would refuse the
    batch. Returns the list of written paths.
    """
    rows = rows.reset_index(drop=True)
    if vet and det is not None:
        chk = verify_rows(rows, det)
        if not chk.ok.all():
            bad = chk[~chk.ok].merge(rows, left_on='row', right_index=True)
            raise ValueError(f'{len(bad)} X05 rows match no catalogue detection (by obsSubID, or within '
                             f'{VET_TIME_S:g} s and {VET_ARCSEC:g}"); nothing written:\n'
                             + bad[[c for c in ('trkSub', 'permID', 'provID', 'obsTime', 'ra', 'dec', 'obsSubID',
                                                'dt_s', 'dpos_arcsec') if c in bad]].head(50).to_string())
    batches = split_batches(rows, header_lines, max_objects, max_bytes)
    if len(batches) <= 1:
        paths = [path]
    else:
        stem = path[:-4] if path.endswith('.psv') else path
        paths = [f'{stem}_{i + 1:03d}.psv' for i in range(len(batches))]
    for p, b in zip(paths, batches or [rows]):
        text = '\n'.join(header_lines + to_psv(b)) + '\n'
        if len(text.encode()) > max_bytes:
            raise ValueError(f'{p} would be {len(text.encode())} bytes, above {max_bytes}')
        with open(p, 'w') as f:
            f.write(text)
    return paths
