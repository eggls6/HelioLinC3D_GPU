"""Simulate one LSST-like field over six nights, link it with HelioLinC3D_GPU, and write the JSON that drives
the animation on the documentation home page (docs/assets/linking-animation.json).

    python examples/animation/make_animation_data.py docs/assets/linking-animation.json
"""
import json
import sys

import numpy as np
import pandas as pd

import heliolinc3d_gpu as hg
from heliolinc3d_gpu import geometry as ge

RAFT, CCD = 0.70, 0.233            # LSST camera: 21 science rafts of 3x3 CCDs, ~3.5 deg across
R_HYP = 2.6                        # hypothesis shown in the animation [au]
TILE = 3.3                          # pointing spacing [deg]
SEED = 7


def focal_plane():
    """CCD rectangles (x0, y0, size) in degrees, relative to the boresight."""
    out = []
    for i in range(5):
        for j in range(5):
            if (i, j) in ((0, 0), (0, 4), (4, 0), (4, 4)):
                continue                                   # corner rafts hold wavefront sensors
            for a in range(3):
                for b in range(3):
                    cx = (i - 2)*RAFT + (a - 1)*CCD
                    cy = (j - 2)*RAFT + (b - 1)*CCD
                    out.append((cx - CCD/2 + 0.004, cy - CCD/2 + 0.004, CCD - 0.008))
    return out


def tangent(df):
    u = ge.radec_to_ecliptic_unit(np, df.RA.values, df.DEC.values)   # opposition is +x at tref
    return np.degrees(np.arcsin(u[:, 1])), np.degrees(np.arcsin(u[:, 2]))


def main(out):
    rng = np.random.default_rng(SEED)
    nights = (0, 1, 3, 6, 9, 12)
    det = hg.make_synthetic(n_mba=260, n_neo=8, nights=nights, field_deg=5.6, false_per_visit=420,
                            visit_gap=0.021, seed=SEED)
    xi, eta = tangent(det)
    det['xi'], det['eta'] = xi, eta
    # 3x3 pointings per night, each visited twice; keep what lands on a CCD of the visit's pointing
    ccds = np.array(focal_plane())
    tiles = [(TILE*i, TILE*j) for j in (1, 0, -1) for i in (-1, 0, 1)]
    det['visit'] = det.groupby('night').time.rank(method='dense').astype(int) - 1      # 0/1 within a night
    keep = np.zeros(len(det), bool); tile_of = np.full(len(det), -1)
    for k, (tx, ty) in enumerate(tiles):
        dx, dy = det.xi.values - tx, det.eta.values - ty
        on = ((dx[:, None] >= ccds[:, 0]) & (dx[:, None] < ccds[:, 0] + ccds[:, 2]) &
              (dy[:, None] >= ccds[:, 1]) & (dy[:, None] < ccds[:, 1] + ccds[:, 2])).any(axis=1)
        new = on & (tile_of < 0)
        tile_of[new] = k; keep |= on
    det = det[keep].assign(tile=tile_of[keep]).reset_index(drop=True)
    det['obsId'] = np.arange(len(det))
    print(len(det), 'detections on the focal plane;', det.obj.str[0].value_counts().to_dict())

    # link
    L = hg.HelioLinC(det)
    res = L.run(hg.hypothesis_grid(1.6, 4.0, 16, 0.008, 5))
    good, used = [], set()
    for k in range(len(res)):
        if res.chi2_red.iat[k] >= 10:
            break
        ids = set(res.obsIds.iat[k].tolist())
        if used.isdisjoint(ids):
            good.append(k); used |= ids
    res = res.iloc[good]
    obj = det.obj.values
    pure = [len(set(obj[list(i)])) == 1 and obj[i[0]] != 'FD' for i in res.obsIds]
    print('linkages', len(res), 'pure', sum(pure))

    # one hypothesis (r = R_HYP au, rdot = 0): every arrow (pair of same-night detections) becomes a heliocentric
    # position at tref; we store where the arrow was observed and where it lands at tref, seen from the observer
    pi, pj = L.p_host[:, 0], L.p_host[:, 1]
    same = (obj[pi] == obj[pj]) & (obj[pi] != 'FD')
    objid = {o: n for n, o in enumerate(sorted(set(obj[obj != 'FD'])))}
    sel, X, V, rho = L._arrows(R_HYP, 0.0, 1)
    sel = np.asarray(sel); X = np.asarray(X)
    lab = np.where(same[sel], [objid.get(o, -1) for o in obj[pi[sel]]], -1)
    T = det.time.values
    E = np.array([np.polyval(np.polyfit(T - L.tref, det[c].values, 2), 0.0) for c in ('x_obs', 'y_obs', 'z_obs')])
    D = X - E
    D /= np.linalg.norm(D, axis=1)[:, None]
    end = np.degrees(np.arcsin(D[:, 1:3]))                       # same tangent-plane convention as tangent()
    start = 0.5*(det[['xi', 'eta']].values[pi[sel]] + det[['xi', 'eta']].values[pj[sel]])
    collapse = dict(r=R_HYP, a=np.round(start, 3).ravel().tolist(), b=np.round(end, 3).ravel().tolist(),
                    o=lab.tolist())
    print('arrows', len(sel), 'false/mixed', int((lab < 0).sum()))

    # payload
    tracks = []
    for ids in res.obsIds[pure]:
        d = det.iloc[np.sort(np.asarray(ids))].sort_values('time')
        tracks.append(dict(o=objid[d.obj.iat[0]], p=np.round(d[['xi', 'eta']].values, 3).ravel().tolist()))
    stars = np.round(np.column_stack([rng.uniform(-5.4, 5.4, 2600), rng.uniform(-5.4, 5.4, 2600),
                                      rng.power(0.35, 2600)]), 3)
    payload = dict(
        ccds=np.round(ccds, 3).ravel().tolist(), tiles=tiles, nights=list(nights),
        det=dict(xi=np.round(det.xi.values, 3).tolist(), eta=np.round(det.eta.values, 3).tolist(),
                 night=det.night.astype(int).tolist(), visit=det.visit.astype(int).tolist(),
                 tile=det.tile.astype(int).tolist(),
                 o=[objid.get(o, -1) for o in det.obj.values]),
        stars=stars.ravel().tolist(), collapse=collapse, tracks=tracks,
        stats=dict(n_det=int(len(det)), n_false=int((det.obj == 'FD').sum()),
                   n_obj=int(det.obj[det.obj != 'FD'].nunique()), n_linked=int(sum(pure)),
                   n_impure=int(len(pure) - sum(pure))))
    with open(out, 'w') as fh:
        json.dump(payload, fh, separators=(',', ':'))
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'docs/assets/linking-animation.json')
