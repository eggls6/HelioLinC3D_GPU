"""Rubin (X05) SARC submission criteria and MPC ITF-to-ITF acceptance rules, checked per linkage.

The MPC's Singletons and Archival Observations Committee (SARC) process makes Rubin vet community linkages of
X05 data before they go to the MPC. Rubin's guidance (M. Jurić, draft of 24 Nov 2026) asks for linkages that
satisfy the MPC ITF-to-ITF linking rules plus one of:

- **Rule A.** Every submitted night has at least two detections, and the orbit fitted to the submitted
  detections has chi^2/dof <= 2. A linkage with only three such nights also needs at least two single-detection
  nights within 10 days of them, on which the detection lies within 0.6" of the position predicted by the orbit
  fitted to the three nights alone.
- **Rule B (TNOs, a >= 30 au).** At least 8 detections on at least 6 nights within 30 days, at least one night
  with two or more detections, and chi^2/dof <= 2. Single-detection nights may be submitted.

and no detection already attributed to another object. The MPC rules applied before orbit fitting are: at
least 3 nights, an arc of at least 3 days, at most 15 days for 3 nights, and an arc that does not both start
and end with a single-detection night. After fitting: RMS <= 0.25" for 3 nights with an arc < 15 days, or for
more nights with an arc < 10 days (the MPC accepts a larger RMS when the orbit is well determined; this check
does not estimate orbit quality, so it is stricter). Multi-apparition rules are not checked.

The chi^2 uses the uncertainties that would be submitted: the catalog errors with a 0.01" floor in quadrature
(`sigma='catalog'`), or the linker's `sigma_arcsec` (`sigma='linker'`). Passing this check does not mean Rubin
or the MPC will accept a linkage; their decision is final.
"""
import numpy as np
import pandas as pd

from . import chi2 as chi2mod
from . import geometry as ge
from .constants import GM
from .propagate import propagate

CHI2_DOF_MAX = 2.0
CONFIRM_ARCSEC = 0.6
CONFIRM_DAYS = 10.0
TNO_A_AU = 30.0
RMS_MAX_ARCSEC = 0.25
ADES_FLOOR_ARCSEC = 0.01


def catalog_sigma(det, floor=ADES_FLOOR_ARCSEC):
    """Per-detection 1-sigma [arcsec] as submitted in ADES: sqrt((rmsRA^2 + rmsDec^2)/2), each with `floor`."""
    if {'raErr', 'decErr'} <= set(det.columns):
        sra = np.hypot(3600*det.raErr.values.astype(float), floor)
        sde = np.hypot(3600*det.decErr.values.astype(float), floor)
        s = np.sqrt(0.5*(sra**2 + sde**2))
        fallback = det.sigma_arcsec.values if 'sigma_arcsec' in det else np.full(len(det), 0.1)
        return np.where(np.isfinite(s), s, fallback)
    return det.sigma_arcsec.values.astype(float) if 'sigma_arcsec' in det else np.full(len(det), 0.1)


def semimajor_axis(S):
    """Osculating heliocentric semimajor axis [au] of states (n, 6); negative for hyperbolic orbits."""
    r = np.linalg.norm(S[:, :3], axis=1)
    v2 = np.sum(S[:, 3:6]**2, axis=1)
    return 1.0/(2.0/r - v2/GM)


def fit_subsets(det, subsets, S0, epoch0, sig_arcsec, iters=100):
    """Batched two-body fits of detection subsets.

    Args:
        det: detections (linker input).
        subsets: list of integer row-index arrays into `det`.
        S0: (K, 6) starting states at `epoch0` (K,), e.g. the linker's fitted states.
        sig_arcsec: per-detection sigma [arcsec] for all rows of `det`.

    Returns:
        states (K, 6) at the middle of each subset, epochs (K,), chi2 (K,), dof (K,), and a list of per-detection
        angular residuals [arcsec].
    """
    t_all = det.time.values.astype(float)
    epoch = np.array([0.5*(t_all[s].min() + t_all[s].max()) for s in subsets])
    x1, v1 = propagate(np, S0[:, :3], S0[:, 3:6], epoch - epoch0)
    S1 = np.concatenate([x1, v1], axis=1)
    ci = np.concatenate([np.full(len(s), k) for k, s in enumerate(subsets)])
    mem = np.concatenate(subsets)
    u = ge.radec_to_ecliptic_unit(np, det.RA.values[mem], det.DEC.values[mem])
    o = det[['x_obs', 'y_obs', 'z_obs']].values[mem].astype(float)
    tt = t_all[mem] - epoch[ci]
    S, c2, dof = chi2mod.refine(np, S1, ci, u, tt, o, np.radians(sig_arcsec[mem]/3600), 0.0, iters=iters)
    res = residuals_arcsec(S, ci, u, tt, o)
    split = np.cumsum([len(s) for s in subsets])[:-1]
    return S, epoch, c2, dof, np.split(res, split)


def residuals_arcsec(S, ci, u, t, o):
    """Angular distance [arcsec] between observed unit vectors and those predicted by states S (times from 0)."""
    up = chi2mod._predict(np, S, ci, t, o, 0.0)
    return np.degrees(np.arccos(np.clip(np.sum(up*u, axis=1), -1, 1)))*3600


def predict_offsets(det, rows, S, epoch):
    """Offsets [arcsec] of detections `rows` from the positions predicted by one state S at `epoch`."""
    u = ge.radec_to_ecliptic_unit(np, det.RA.values[rows], det.DEC.values[rows])
    o = det[['x_obs', 'y_obs', 'z_obs']].values[rows].astype(float)
    return residuals_arcsec(S[None, :], np.zeros(len(rows), int), u, det.time.values[rows] - epoch, o)


def mpc_prefit(t, night):
    """MPC ITF-to-ITF rules that need no orbit. Returns (ok, reason, arc_days)."""
    un, cnt = np.unique(night, return_counts=True)
    arc = float(t.max() - t.min())
    if len(un) < 3:
        return False, 'MPC: fewer than 3 nights', arc
    if arc < 3.0:
        return False, 'MPC: arc shorter than 3 days', arc
    if len(un) == 3 and arc > 15.0:
        return False, 'MPC: 3 nights over more than 15 days', arc
    if cnt[0] == 1 and cnt[-1] == 1:
        return False, 'MPC: arc starts and ends with single-detection nights', arc
    return True, '', arc


def rms_needed(n_nights, arc):
    """Whether the MPC applies its 0.25" RMS limit to an arc of `n_nights` nights over `arc` days."""
    return (n_nights == 3 and arc < 15.0) or (n_nights > 3 and arc < 10.0)


def check_linkages(det, result, sigma='catalog', known_column=None, chi2_iters=100):
    """Check each linkage against the Rubin SARC criteria and the MPC ITF-to-ITF rules.

    Args:
        det: detections (linker input; the PPDB converter keeps `raErr`, `decErr` for `sigma='catalog'`).
        result: linker output with `obsIds`, `x`..`vz`, `epoch`.
        sigma: 'catalog' (ADES uncertainties: catalog errors with a 0.01" floor) or 'linker' (`sigma_arcsec`).
        known_column: detection column naming an object already attributed to a detection (e.g. `obj` from
            `heliolinc3d-gpu ppdb --truth`); linkages containing such detections fail.

    Returns:
        `result` with added columns: `sarc_ok`, `sarc_rule` ('A', 'A3' or 'B'), `sarc_reason` (why it fails),
        `sarc_chi2_dof`, `sarc_rms_arcsec`, `sarc_a_au`, `sarc_arc_days`, `n_tracklet_nights`,
        `submit_obsIds` (detections to submit), `confirm_obsIds` (single-night confirmations for rule A3) and
        `sarc_unique` (passing, and sharing no detection with a better passing linkage; submit only these).
    """
    det = det.reset_index(drop=True)
    sig = catalog_sigma(det) if sigma == 'catalog' else det.sigma_arcsec.values.astype(float)
    pos = pd.Index(det.obsId.values)
    t_all, night_all = det.time.values.astype(float), det.night.values
    known = None
    if known_column and known_column in det:
        k = det[known_column].astype(str).str.strip()
        known = ~k.isin(('', 'nan', 'None', 'NaN', '<NA>', 'FD')).values
    K = len(result)
    out = result.reset_index(drop=True).copy()
    S0 = out[['x', 'y', 'z', 'vx', 'vy', 'vz']].values.astype(float) if K else np.zeros((0, 6))
    ep0 = out.epoch.values.astype(float) if K else np.zeros(0)
    rows = [pos.get_indexer(np.asarray(ids)) for ids in out.obsIds]

    # plan the fits: rule A uses the tracklet nights, rule B all detections
    plan = []                               # (linkage, kind, subset rows)
    info = [{'ok': False, 'rule': '', 'reason': '', 'chi': np.nan, 'rms': np.nan, 'a': np.nan, 'arc': np.nan,
             'ntn': 0, 'submit': [], 'confirm': []} for _ in range(K)]
    for k, r in enumerate(rows):
        if (r < 0).any():
            info[k]['reason'] = 'detections not in the detection table'
            continue
        if known is not None and known[r].any():
            info[k]['reason'] = 'contains detections attributed to a known object'
            continue
        un, cnt = np.unique(night_all[r], return_counts=True)
        tn = un[cnt >= 2]
        info[k]['ntn'] = len(tn)
        ra = r[np.isin(night_all[r], tn)]
        if len(tn) >= 3:
            plan.append((k, 'A', ra))
        plan.append((k, 'B', r))
    if plan:
        S, ep, c2, dof, res = fit_subsets(det, [p[2] for p in plan], S0[[p[0] for p in plan]],
                                          ep0[[p[0] for p in plan]], sig, chi2_iters)
    for j, (k, kind, sub) in enumerate(plan):
        if info[k]['ok']:
            continue
        a = semimajor_axis(S[j:j + 1])[0]
        chi = c2[j]/max(dof[j], 1)
        rms = float(np.sqrt(np.mean(res[j]**2)/2))           # per coordinate
        t, n = t_all[sub], night_all[sub]
        ok, why, arc = mpc_prefit(t, n)
        nn = len(np.unique(n))
        if kind == 'A':
            confirm = []
            if info[k]['ntn'] == 3:
                r = rows[k]
                single = r[~np.isin(night_all[r], np.unique(n))]
                near = single[(t_all[single] >= t.min() - CONFIRM_DAYS) & (t_all[single] <= t.max() + CONFIRM_DAYS)]
                if len(near):
                    off = predict_offsets(det, near, S[j], ep[j])
                    good = near[off <= CONFIRM_ARCSEC]
                    # one confirmation per night
                    _, first = np.unique(night_all[good], return_index=True)
                    confirm = good[first].tolist()
                if ok and len(confirm) < 2:
                    ok, why = False, f'rule A: 3 tracklet nights but {len(confirm)} confirming single nights'
        else:
            span = t.max() - t.min()
            if not a >= TNO_A_AU:
                ok, why = False, why or (f'rule A: {info[k]["ntn"]} tracklet nights; rule B: a = {a:.1f} au < 30')
            elif len(sub) < 8 or nn < 6 or span > 30.0 or info[k]['ntn'] < 1:
                ok, why = False, why or 'rule B: needs >= 8 detections on >= 6 nights within 30 days'
        if ok and not chi <= CHI2_DOF_MAX:
            ok, why = False, f'chi2/dof = {chi:.2f} > 2'
        if ok and rms_needed(nn, arc) and rms > RMS_MAX_ARCSEC:
            ok, why = False, f'MPC: RMS {rms:.2f}" > 0.25" for {nn} nights over {arc:.1f} days'
        d = info[k]
        if ok:
            d.update(ok=True, rule=('A3' if kind == 'A' and d['ntn'] == 3 else kind), reason='', chi=chi, rms=rms,
                     a=a, arc=arc, submit=sub.tolist(), confirm=confirm if kind == 'A' else [])
        elif not d['reason'] or kind == 'A':
            d.update(reason=why, chi=chi, rms=rms, a=a, arc=arc)
    ids = det.obsId.values
    out['sarc_ok'] = [d['ok'] for d in info]
    out['sarc_rule'] = [d['rule'] for d in info]
    out['sarc_reason'] = [d['reason'] for d in info]
    out['sarc_chi2_dof'] = [d['chi'] for d in info]
    out['sarc_rms_arcsec'] = [d['rms'] for d in info]
    out['sarc_a_au'] = [d['a'] for d in info]
    out['sarc_arc_days'] = [d['arc'] for d in info]
    out['n_tracklet_nights'] = [d['ntn'] for d in info]
    out['submit_obsIds'] = [ids[np.array(d['submit'], int)] for d in info]
    out['confirm_obsIds'] = [ids[np.array(d['confirm'], int)] for d in info]
    out['sarc_unique'] = unique_passing(info)
    return out


def unique_passing(info):
    """Greedy choice of passing linkages that share no detection: most submitted detections first, then lowest
    chi^2/dof. Overlapping linkages are usually fragments of one object, which must be submitted only once."""
    order = sorted((k for k, d in enumerate(info) if d['ok']), key=lambda k: (-len(info[k]['submit']), info[k]['chi']))
    used, keep = set(), np.zeros(len(info), bool)
    for k in order:
        rows = set(info[k]['submit']) | set(info[k]['confirm'])
        if rows & used:
            continue
        keep[k] = True
        used |= rows
    return keep
