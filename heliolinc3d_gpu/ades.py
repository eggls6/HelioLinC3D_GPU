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
_B36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def trksub(prefix, k, width=8):
    """Tracklet id: `prefix` followed by k in base 36, zero-padded to `width` characters in total."""
    n = width - len(prefix)
    if n < 2:
        raise ValueError('trkSub prefix must leave at least 2 characters (max length 8)')
    s = ''
    while True:
        k, r = divmod(k, 36)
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


def ades_rows(det, linkages, ids_column='submit_obsIds', prefix='HL', start=0):
    """One ADES row per submitted detection. Returns a DataFrame with the ADES columns as strings."""
    det = det.reset_index(drop=True)
    pos = pd.Index(det.obsId.values)
    parts = []
    for ids in linkages[ids_column]:
        r = pos.get_indexer(np.asarray(ids))
        if len(r) == 0 or (r < 0).any():
            continue
        parts.append(pd.DataFrame({'row': r, 'trkSub': trksub(prefix, start + len(parts))}))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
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
    return out.sort_values(['trkSub', 'obsTime'], kind='stable').reset_index(drop=True)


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
    w = {c: max([len(c)] + [len(str(v)) for v in rows[c]]) for c in COLUMNS}
    lines = ['|'.join(c.ljust(w[c]) for c in COLUMNS)]
    for rec in rows[COLUMNS].itertuples(index=False):
        lines.append('|'.join(str(v).rjust(w[c]) for c, v in zip(COLUMNS, rec)))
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
