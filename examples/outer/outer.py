"""Synthetic check of an outer-Solar-System HelioLinC3D_GPU run (Trojans, Centaurs, TNOs).

usage: python examples/outer/outer.py ELONG_DEG RMIN RMAX NR RDOTMAX NRDOT RATEMAX CR [NIGHTS STEP SEED FALSE_PER_DEG2]
Field: 8 deg half-width square centred at solar elongation ELONG on the ecliptic; circular Earth; 2 visits per
night 36 min apart; light time; 0.1" noise; uniform false detections plus a main-belt background.
"""
import sys, time
import numpy as np, pandas as pd
from heliolinc3d_gpu.synthetic import _elements_to_state, _earth, _to_radec, evaluate
from heliolinc3d_gpu.propagate import propagate
from heliolinc3d_gpu.constants import C_AU_DAY
from heliolinc3d_gpu.linker import HelioLinC, hypothesis_grid

POPS = {  # tag: (a range, e range, i sigma deg, extra)
    'J': ((5.1, 5.3), (0.0, 0.15), 12),      # Jupiter Trojans
    'K': ((6.0, 30.0), (0.0, 0.5), 15),      # Centaurs (q > 5.5 enforced)
    'S': ((9.45, 9.65), (0.0, 0.1), 10),     # Saturn co-orbitals (hypothetical)
    'U': ((19.1, 19.3), (0.0, 0.1), 10),     # Uranus Trojans
    'T': ((30.0, 30.2), (0.0, 0.1), 12),     # Neptune Trojans
    'P': ((39.2, 39.6), (0.1, 0.3), 10),     # Plutinos
    'L': ((42.0, 47.0), (0.0, 0.1), 5),      # classical KBOs
    'X': ((50.0, 100.0), (0.3, 0.6), 15),    # scattered disk (q > 30 enforced)
    'M': ((2.1, 3.3), (0.0, 0.25), 8),       # main-belt background
}


def main(elong, rmin, rmax, nr, rdmax, nrd, ratemax, cr, nights=29, step=2, seed=1, fdens=80.0, nper=40, nmba=300, **lkw):
    rng = np.random.default_rng(seed)
    tref, field = 61000.0, 8.0
    nights_d = np.arange(0, nights, step).astype(float)
    t0 = tref - 0.5*nights_d.max()
    E0 = _earth(tref, tref)
    ang = np.radians(180 - elong)              # rotate the anti-Sun direction towards the Sun by 180-elong
    c0 = E0/np.linalg.norm(E0)
    centre = np.array([np.cos(ang)*c0[0] - np.sin(ang)*c0[1], np.sin(ang)*c0[0] + np.cos(ang)*c0[1], 0.0])
    ex = np.array([-centre[1], centre[0], 0.0]); ez = np.array([0.0, 0.0, 1.0])

    def in_field(P, o):
        d = P - o; d = d/np.linalg.norm(d, axis=1)[:, None]
        return (np.abs(np.degrees(np.arcsin(d @ ex))) < field) & (np.abs(np.degrees(np.arcsin(d @ ez))) < field) & (d @ centre > 0)

    X, V, names = [], [], []
    for tag, (ar, er, isig) in POPS.items():
        n = nmba if tag == 'M' else nper
        got = 0
        while got < n:
            m = 400000
            a = rng.uniform(*ar, m); e = rng.uniform(*er, m); inc = np.abs(rng.normal(0, np.radians(isig), m))
            ok = np.ones(m, bool)
            if tag == 'K': ok &= a*(1 - e) > 5.5
            if tag == 'X': ok &= a*(1 - e) > 30
            x, v = _elements_to_state(a, e, inc, *rng.uniform(0, 2*np.pi, (3, m)))
            k = np.flatnonzero(ok & in_field(x, E0))[:n - got]
            X.append(x[k]); V.append(v[k]); names += [f'{tag}{got + i:04d}' for i in range(len(k))]
            got += len(k)
    X, V, names = np.vstack(X), np.vstack(V), np.array(names)
    area = (2*field)**2
    nfalse = rng.poisson(fdens*area)
    rows, sig = [], np.radians(0.1/3600)
    for nid, dn in enumerate(nights_d):
        for k in range(2):
            t = t0 + dn + k*0.025
            o = _earth(t, tref)
            P, _ = propagate(np, X, V, np.full(len(X), t - tref))
            for _ in range(2):
                rho = np.linalg.norm(P - o, axis=1)
                P, _ = propagate(np, X, V, t - tref - rho/C_AU_DAY)
            ra, de = _to_radec(P - o)
            de = de + np.degrees(rng.normal(0, sig, len(X)))
            ra = ra + np.degrees(rng.normal(0, sig, len(X)))/np.cos(np.radians(de))
            keep = in_field(P, o)
            a1, a2 = rng.uniform(-1, 1, (2, nfalse))*np.sin(np.radians(field))
            dirs = centre[None, :]*np.sqrt(1 - a1**2 - a2**2)[:, None] + a1[:, None]*ex + a2[:, None]*ez
            fra, fde = _to_radec(dirs)
            D = pd.concat([pd.DataFrame(dict(obj=names[keep], time=t, RA=ra[keep], DEC=de[keep])),
                           pd.DataFrame(dict(obj='FD', time=t, RA=fra, DEC=fde))], ignore_index=True)
            D['night'] = nid; D['station'] = 0; D[['x_obs', 'y_obs', 'z_obs']] = o
            rows.append(D)
    det = pd.concat(rows, ignore_index=True).sort_values('time', kind='stable').reset_index(drop=True)
    det.insert(0, 'obsId', np.arange(len(det))); det['sigma_arcsec'] = 0.1
    tc = time.time()
    import os, json; lkw.update(json.loads(os.environ.get('LKW', '{}')))   # extra HelioLinC options as JSON
    L = HelioLinC(det, cr=cr, batch_pairs=None, tracklet_kw=dict(ratemax_deg=ratemax), **lkw)
    res = L.run(hypothesis_grid(rmin, rmax, nr, rdmax, nrd), progress='off')
    # per-population recovery at chi2_red < 3 (pipeline --chi2-max 3) and 10
    obj = det.set_index('obsId').obj.astype(str)
    nn = det[det.obj != 'FD'].groupby('obj').night.nunique()
    findable = set(nn[nn >= 3].index)
    who = [set(obj.loc[list(ids)]) for ids in res.obsIds] if len(res) else []
    pure = np.array([len(s) == 1 and 'FD' not in s for s in who], bool)
    first = np.array([next(iter(s)) for s in who], object)
    print(f'elong={elong} grid r {rmin}-{rmax} x{nr}, rdot +-{rdmax} x{nrd}, ratemax {ratemax}, cr {cr}, '
          f'{len(nights_d)} nights over {nights} d; dets {len(det)}, tracklets {L.ntracklets}, '
          f'{len(hypothesis_grid(rmin, rmax, nr, rdmax, nrd))} hyps, {time.time() - tc:.0f}s')
    for cut in (3, 10):
        m = res.chi2_red.values < cut if len(res) else np.zeros(0, bool)
        found = set(first[m & pure]) & findable
        line = ' '.join(f'{t}:{sum(o[0] == t for o in found)}/{sum(o[0] == t for o in findable)}' for t in POPS)
        print(f'  chi2<{cut}: {line}  linkages {m.sum()} impure {(m & ~pure).sum()}')
    # full-arc coverage for distant objects
    m = res.chi2_red.values < 3 if len(res) else np.zeros(0, bool)
    best = {}
    for ids, nn_, ok in zip(res.obsIds, res.n_nights, m & pure):
        if ok:
            o = next(iter(set(obj.loc[list(ids)]))); best[o] = max(best.get(o, 0), nn_)
    fr = [best[o]/nn[o] for o in best if o[0] != 'M']
    if fr:
        print(f'  distant objects: mean fraction of nights in best pure linkage {np.mean(fr):.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    f = [float(x) for x in a[:8]]
    main(f[0], f[1], f[2], int(f[3]), f[4], int(f[5]), f[6], f[7],
         *(int(x) for x in a[8:11]), *(float(x) for x in a[11:12]))
