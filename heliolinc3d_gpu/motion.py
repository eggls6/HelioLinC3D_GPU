"""Apparent sky motion of linkages, and an optional minimum-motion cut.

Static sources (stars, galaxies, template artefacts) that are detected on three nights can link into a
"stationary" linkage. The heliocentric fit then puts them far away on an unbound orbit. On Rubin PPDB data
(November 2026) 169 of 239 unidentified linkages moved at about 0.003"/h, while any bound object at
30-300 au along the same lines of sight moves at least about 0.1-0.3"/h because of Earth's motion
(see the guide page *Purity and dense cadence*).

`sky_motion` fits a straight line in the tangent plane of each linkage, weighted by `sigma_arcsec`, and
returns the rate and its 1-sigma error. `min_motion_cut` drops linkages that are significantly slower than a
limit. `heliolinc3d-gpu link` applies it at 0.05"/h by default (`--min-motion 0` turns it off). A very distant
or nearly stationary real object (a TNO near its stationary point, a distant comet) can be slow too, so turn
the cut off when looking for those.
"""
import numpy as np
import pandas as pd

ARCSEC = np.pi / 180 / 3600
DEFAULT_MIN_RATE = 0.05   # arcsec/h, default of the command line cut


def sky_motion(df, det, sigma_default=0.1):
    """Apparent rate of motion of each linkage on the sky.

    Each linkage's detections are projected onto the tangent plane at their mean direction, and a weighted
    straight line is fitted to each coordinate against time. The error of the rate is inflated by the square
    root of the line fit's reduced chi2 when that is above 1.

    Args:
        df: linker output with `obsIds`.
        det: detections with `obsId`, `time` [MJD], `RA`, `DEC` [deg], and optionally `sigma_arcsec`.
        sigma_default: astrometric 1-sigma [arcsec] where `sigma_arcsec` is missing.

    Returns:
        DataFrame with `motion_arcsec_h` and `motion_sigma_arcsec_h` (NaN for linkages with fewer than three
        detections found in `det`, or all at one time), in the order of `df`.
    """
    n = len(df)
    out = pd.DataFrame({'motion_arcsec_h': np.full(n, np.nan), 'motion_sigma_arcsec_h': np.full(n, np.nan)},
                       index=df.index)
    if not n:
        return out
    lens = np.array([len(o) for o in df.obsIds.values])
    ids = np.concatenate([np.asarray(o) for o in df.obsIds.values]) if lens.sum() else np.array([])
    ids = ids.astype(det.obsId.to_numpy().dtype, copy=False)
    row = pd.Index(det.obsId.values).get_indexer(ids)
    grp = np.repeat(np.arange(n), lens)
    ok = row >= 0
    row, grp = row[ok], grp[ok]
    t = det.time.values[row] * 24.0                                       # hours
    ra, dec = np.radians(det.RA.values[row]), np.radians(det.DEC.values[row])
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)
    sig = det.sigma_arcsec.values[row] if 'sigma_arcsec' in det else np.full(len(row), sigma_default)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, sigma_default)
    w = 1.0 / sig**2

    def gsum(v):
        return np.bincount(grp, v, minlength=n)

    m = np.stack([gsum(u[:, k]) for k in range(3)], 1)
    m[np.bincount(grp, minlength=n) == 0] = (1.0, 0.0, 0.0)              # placeholder; result NaN anyway
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    east = np.stack([-m[:, 1], m[:, 0], np.zeros(n)], 1)
    pole = np.hypot(m[:, 0], m[:, 1]) < 1e-9
    east[pole] = (0.0, 1.0, 0.0)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(m, east)
    dot = np.einsum('ij,ij->i', u, m[grp])
    x = np.einsum('ij,ij->i', u, east[grp]) / dot / ARCSEC            # gnomonic, arcsec
    y = np.einsum('ij,ij->i', u, north[grp]) / dot / ARCSEC
    cnt = np.bincount(grp, minlength=n)
    t0 = gsum(t) / np.maximum(cnt, 1)
    tt = t - t0[grp]
    S, St, Stt = gsum(w), gsum(w * tt), gsum(w * tt * tt)
    D = S * Stt - St**2
    with np.errstate(invalid='ignore', divide='ignore'):
        vx = (S * gsum(w * tt * x) - St * gsum(w * x)) / D
        vy = (S * gsum(w * tt * y) - St * gsum(w * y)) / D
        bx = (gsum(w * x) - vx * St) / S
        by = (gsum(w * y) - vy * St) / S
        res = w * ((x - bx[grp] - vx[grp] * tt)**2 + (y - by[grp] - vy[grp] * tt)**2)
        chi2_red = gsum(res) / (2 * cnt - 4)
        sv = np.sqrt(S / D) * np.sqrt(np.maximum(chi2_red, 1.0))
    good = (cnt >= 3) & (D > 0)
    out['motion_arcsec_h'] = np.where(good, np.hypot(vx, vy), np.nan)
    out['motion_sigma_arcsec_h'] = np.where(good, sv, np.nan)
    return out


def min_motion_cut(df, det, min_rate, nsigma=3.0, sigma_default=0.1):
    """Drop linkages that move significantly slower than `min_rate`.

    A linkage is dropped when `motion_arcsec_h + nsigma * motion_sigma_arcsec_h < min_rate`, so a slow linkage
    with a poorly measured rate is kept. Linkages whose rate cannot be measured are kept.

    Args:
        df: linker output with `obsIds`.
        det: detections (see `sky_motion`).
        min_rate: minimum apparent rate [arcsec/h]; None or <= 0 keeps everything.
        nsigma: how far below `min_rate` a rate must be before the linkage is dropped.
        sigma_default: see `sky_motion`.

    Returns:
        (kept rows with `motion_arcsec_h` and `motion_sigma_arcsec_h` added, number dropped).
    """
    mo = sky_motion(df, det, sigma_default)
    d = pd.concat([df.drop(columns=[c for c in mo.columns if c in df.columns]), mo], axis=1)
    if min_rate is None or min_rate <= 0 or not len(d):
        return d, 0
    upper = (mo.motion_arcsec_h + nsigma * mo.motion_sigma_arcsec_h).values
    drop = np.isfinite(upper) & (upper < min_rate)
    return d[~drop].reset_index(drop=True), int(drop.sum())
