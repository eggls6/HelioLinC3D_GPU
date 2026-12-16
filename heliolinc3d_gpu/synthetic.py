"""Small synthetic surveys for quick starts, tests and demonstrations.

The observer model is deliberately simple (circular Earth orbit, optional second station further from the
Sun, e.g. near Sun-Earth L2). Use real observer ephemerides for science runs.
"""
import numpy as np
import pandas as pd

from .constants import GM, C_AU_DAY, OBLIQUITY_J2000_ARCSEC
from .propagate import propagate

_EPS = np.radians(OBLIQUITY_J2000_ARCSEC/3600)


def _elements_to_state(a, e, inc, Om, w, M):
    """Heliocentric ecliptic state from Keplerian elements (elliptic, vectorised)."""
    E = M.copy()
    for _ in range(30):
        E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    b = a*np.sqrt(1 - e*e)
    xo, yo = a*(np.cos(E) - e), b*np.sin(E)
    n = np.sqrt(GM/a**3)
    Ed = n/(1 - e*np.cos(E))
    vxo, vyo = -a*np.sin(E)*Ed, b*np.cos(E)*Ed
    cO, sO, cw, sw, ci, si = np.cos(Om), np.sin(Om), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
    R = np.array([[cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci],
                  [sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci],
                  [sw*si, cw*si]])                     # (3, 2, N)
    x = np.einsum('ijn,jn->ni', R, np.stack([xo, yo]))
    v = np.einsum('ijn,jn->ni', R, np.stack([vxo, vyo]))
    return x, v


def _earth(t, tref):
    L = 2*np.pi*(np.asarray(t) - tref)/365.25
    return np.stack([np.cos(L), np.sin(L), np.zeros_like(L)], axis=-1)


def _sample(rng, n, kind):
    if kind == 'mba':
        a = rng.uniform(2.1, 3.3, n); e = rng.uniform(0, 0.25, n); inc = np.abs(rng.normal(0, np.radians(8), n))
    else:                                              # NEO-like: q < 1.3 au
        a = rng.uniform(0.9, 2.8, n); q = rng.uniform(0.75, 1.3, n); e = np.clip(1 - q/a, 0.02, 0.8)
        inc = np.abs(rng.normal(0, np.radians(15), n))
    return a, e, inc, rng.uniform(0, 2*np.pi, n), rng.uniform(0, 2*np.pi, n), rng.uniform(0, 2*np.pi, n)


def _to_radec(d):
    d = d/np.linalg.norm(d, axis=1)[:, None]
    x, y, z = d[:, 0], np.cos(_EPS)*d[:, 1] - np.sin(_EPS)*d[:, 2], np.sin(_EPS)*d[:, 1] + np.cos(_EPS)*d[:, 2]
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(np.clip(z, -1, 1)))


def make_synthetic(n_mba=200, n_neo=20, nights=(0, 1, 3, 6, 9, 12), visits_per_night=2, visit_gap=0.025,
                   field_deg=8.0, false_per_visit=200, stations=1, l2_offset=0.01, sigma_arcsec=0.1,
                   tref=61000.0, seed=1, n_iso=0, n_comet=0, iso_vinf_kms=(10.0, 60.0), comet_inv_a=(-2e-3, 2e-3),
                   iso_rho_au=(0.3, 4.0)):
    """Simulate an opposition field observed on a few nights by one or two stations.

    Args:
        n_mba: number of main-belt objects inside the field at the reference epoch.
        n_neo: number of near-Earth objects inside the field at the reference epoch (within 1.5 au).
        nights: night offsets [days] from the first night.
        visits_per_night: visits per night and station (2 makes one tracklet per night).
        visit_gap: time between visits of a night [days].
        field_deg: half-width of the square field centred on opposition [deg].
        false_per_visit: uniformly distributed false detections added per visit.
        stations: 1 (Earth) or 2 (Earth plus an observer `l2_offset` au further from the Sun).
        l2_offset: heliocentric distance offset of the second station [au].
        sigma_arcsec: astrometric noise (1-sigma per coordinate).
        tref: MJD of the middle of the observing window.
        seed: random seed.
        n_iso: number of interstellar objects (hyperbolic, excess speed uniform in `iso_vinf_kms` [km/s],
            isotropic directions) inside the field at the reference epoch, `iso_rho_au` from the observer.
        n_comet: number of near-parabolic comets (1/a uniform in `comet_inv_a` [1/au], negative = hyperbolic,
            isotropic directions) inside the field at the reference epoch, 0.5 to 5 au from the observer.
        iso_vinf_kms: (min, max) hyperbolic excess speed of the interstellar objects [km/s].
        comet_inv_a: (min, max) inverse semi-major axis of the comets [1/au].
        iso_rho_au: (min, max) observer distance of the interstellar objects at the reference epoch [au].

    Returns:
        DataFrame with the input columns `HelioLinC` expects plus the truth column `obj`
        (`M...` main belt, `N...` NEO, `I...` interstellar, `C...` comet, `FD` false detection).
    """
    rng = np.random.default_rng(seed)
    nights = np.asarray(nights, float)
    t0 = tref - 0.5*(nights.max() - nights.min()) - nights.min()
    E0 = _earth(tref, tref)
    centre = E0/np.linalg.norm(E0)                     # opposition: anti-Sun direction seen from Earth
    ex = np.array([-centre[1], centre[0], 0.0]); ez = np.array([0.0, 0.0, 1.0])

    def in_field(P, o, w):
        d = P - o; d = d/np.linalg.norm(d, axis=1)[:, None]
        return (np.abs(np.degrees(np.arcsin(d @ ex))) < w) & (np.abs(np.degrees(np.arcsin(d @ ez))) < w) & (d @ centre > 0)

    X, V, names = [], [], []
    for kind, n, tag in (('mba', n_mba, 'M'), ('neo', n_neo, 'N')):
        got = 0
        while got < n:
            x, v = _elements_to_state(*_sample(rng, 200000, kind))
            ok = in_field(x, E0, field_deg)
            if kind == 'neo':
                ok &= np.linalg.norm(x - E0, axis=1) < 1.5
            k = np.flatnonzero(ok)[:n - got]
            X.append(x[k]); V.append(v[k]); names += [f'{tag}{got + i:05d}' for i in range(len(k))]
            got += len(k)
    for tag, n, rho_range in (('I', n_iso, iso_rho_au), ('C', n_comet, (0.5, 5.0))):
        if not n:
            continue
        # directions inside the field, ranges uniform; isotropic velocity with the speed of the chosen energy
        a1, a2 = rng.uniform(-1, 1, (2, n))*np.sin(np.radians(0.95*field_deg))
        d = centre[None, :]*np.sqrt(1 - a1**2 - a2**2)[:, None] + a1[:, None]*ex + a2[:, None]*ez
        x = E0[None, :] + rng.uniform(*rho_range, n)[:, None]*d
        r = np.linalg.norm(x, axis=1)
        if tag == 'I':
            v2 = 2*GM/r + (rng.uniform(*iso_vinf_kms, n)*86400/149597870.7)**2
        else:
            v2 = GM*(2/r - rng.uniform(*comet_inv_a, n))
        w = rng.normal(size=(n, 3)); w /= np.linalg.norm(w, axis=1)[:, None]
        X.append(x); V.append(w*np.sqrt(v2)[:, None]); names += [f'{tag}{i:05d}' for i in range(n)]
    X, V, names = np.vstack(X), np.vstack(V), np.array(names)

    rows = []
    sig = np.radians(sigma_arcsec/3600)
    for night_id, dn in enumerate(nights):
        for st in range(stations):
            for k in range(visits_per_night):
                t = t0 + dn + k*visit_gap + 0.004*st
                o = _earth(t, tref)*(1.0 + l2_offset*st)
                P, _ = propagate(np, X, V, np.full(len(X), t - tref))
                for _ in range(2):                     # light time
                    rho = np.linalg.norm(P - o, axis=1)
                    P, _ = propagate(np, X, V, t - tref - rho/C_AU_DAY)
                ra, de = _to_radec(P - o)
                de = de + np.degrees(rng.normal(0, sig, len(X)))
                ra = ra + np.degrees(rng.normal(0, sig, len(X)))/np.cos(np.radians(de))
                keep = in_field(P, o, field_deg)
                D = pd.DataFrame(dict(obj=names[keep], time=t, RA=ra[keep], DEC=de[keep]))
                # false detections, uniform in the field
                a1, a2 = rng.uniform(-1, 1, (2, false_per_visit))*np.sin(np.radians(field_deg))
                dirs = centre[None, :]*np.sqrt(1 - a1**2 - a2**2)[:, None] + a1[:, None]*ex + a2[:, None]*ez
                fra, fde = _to_radec(dirs)
                F = pd.DataFrame(dict(obj='FD', time=t, RA=fra, DEC=fde))
                D = pd.concat([D, F], ignore_index=True)
                D['night'] = night_id; D['station'] = st
                D[['x_obs', 'y_obs', 'z_obs']] = o
                rows.append(D)
    df = pd.concat(rows, ignore_index=True).sort_values('time', kind='stable').reset_index(drop=True)
    df.insert(0, 'obsId', np.arange(len(df)))
    df['sigma_arcsec'] = sigma_arcsec
    return df


def evaluate(detections, result, min_nights=3, cuts=(np.inf, 100, 10, 3)):
    """Score a linking result against the truth column `obj` of the detections.

    An object counts as findable if it has detections on at least `min_nights` nights. A cluster is pure if
    all its detections belong to one real object (`FD` and empty labels are false detections).

    Returns:
        DataFrame with one row per reduced-chi^2 cut: objects found per class (MBA `M`, NEO `N`,
        ISO `I`, comet `C`, other; classes without findable objects are left out),
        cluster count and impure-cluster count.
    """
    obj = detections.set_index('obsId').obj.astype(str)
    nn = detections[detections.obj.astype(str) != 'FD'].groupby('obj').night.nunique()
    findable = set(nn[nn >= min_nights].index)
    classes = ('MBA', 'NEO', 'ISO', 'comet', 'other')
    cls = lambda o: {'M': 'MBA', 'N': 'NEO', 'I': 'ISO', 'C': 'comet'}.get(o[:1], 'other')
    nfind = {c: sum(cls(o) == c for o in findable) for c in classes}
    who = [set(obj.loc[list(ids)]) for ids in result.obsIds] if len(result) else []
    pure = np.array([len(s) == 1 and next(iter(s)) not in ('FD', '', 'nan') for s in who], bool)
    first = np.array([next(iter(s)) for s in who], object)
    out = []
    for c in cuts:
        m = (result.chi2_red.values < c) if len(result) else np.zeros(0, bool)
        found = set(first[m & pure]) & findable
        row = {'chi2_red <': c, 'clusters': int(m.sum()), 'impure': int((m & ~pure).sum())}
        for k in classes:
            if nfind[k]:
                row[k] = f'{sum(cls(o) == k for o in found)}/{nfind[k]}'
        out.append(row)
    return pd.DataFrame(out)
