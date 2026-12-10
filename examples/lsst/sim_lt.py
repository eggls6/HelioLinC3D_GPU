"""LSST-like 14-night simulation for one ecliptic box.
Usage: sim.py window.csv out.csv dl_min dl_max beta_min beta_max seed neo_oversample mba_norm
Cadence: Rubin baseline_v2.0_1yr (from the Sorcha wheel). Observer: astropy built-in ephemeris + Rubin site.
Populations (stand-ins): NEOMOD-like NEOs (NOT NEOMOD3), simple main belt. 2-body heliocentric, no light time."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import common as c  # examples/lsst/common.py
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, EarthLocation, GeocentricTrueEcliptic, SkyCoord, get_sun
import astropy.units as u
from astropy.utils import iers; iers.conf.auto_download = False; iers.conf.auto_max_age = None
win, out = sys.argv[1], sys.argv[2]
dl0, dl1, b0, b1 = map(float, sys.argv[3:7]); seed = int(sys.argv[7]); neo_os = int(sys.argv[8]); mba_norm = float(sys.argv[9])
rng = np.random.default_rng(seed)
V = pd.read_csv(win)
tmid = 0.5*(V.observationStartMJD.min() + V.observationStartMJD.max())
slon = get_sun(Time(tmid, format='mjd')).transform_to(GeocentricTrueEcliptic()).lon.deg
lam0, lam1 = (slon + dl0) % 360, (slon + dl1) % 360
def inbox(lam, bet, m=0.0):
    d = (lam - lam0) % 360
    return (d <= ((lam1 - lam0) % 360) + m) | (d >= 360 - m), (bet >= b0 - m) & (bet <= b1 + m)
okl, okb = inbox(V.lam.values, V.bet.values)
V = V[okl & okb].sort_values('observationStartMJD').reset_index(drop=True)
print('visits in box', len(V), 'nights', V.night.nunique())
t = Time(V.observationStartMJD.values, format='mjd', scale='tai')
loc = EarthLocation.from_geodetic(-70.7494*u.deg, -30.2446*u.deg, 2663*u.m)
gc = loc.get_gcrs(t).cartesian.xyz.to(u.au).value.T
eh = (get_body_barycentric('earth', t, ephemeris='builtin') - get_body_barycentric('sun', t, ephemeris='builtin')).xyz.to(u.au).value.T
oi = eh + gc
O = np.stack([oi[:, 0], c.CE*oi[:, 1] + c.SE*oi[:, 2], -c.SE*oi[:, 1] + c.CE*oi[:, 2]], 1)   # ICRS -> ecliptic J2000
T = V.observationStartMJD.values; tref = 0.5*(T.min() + T.max())
cen = c.radec2ecl(V.fieldRA.values, V.fieldDec.values)
R_FOV = 1.75
nights = np.unique(V.night.values)
nidx = {n: np.where(V.night.values == n)[0] for n in nights}

def kep2state(a, e, inc, Om, w, M):
    E = M.copy()
    for _ in range(40): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    x = a*(np.cos(E) - e); y = a*np.sqrt(1 - e*e)*np.sin(E)
    n = np.sqrt(c.GM/a**3); r = a*(1 - e*np.cos(E))
    vx = -a*n*np.sin(E)/(r/a); vy = a*n*np.sqrt(1 - e*e)*np.cos(E)/(r/a)
    co, so, ci, si, cw, sw = np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc), np.cos(w), np.sin(w)
    R = np.array([[co*cw - so*sw*ci, -co*sw - so*cw*ci], [so*cw + co*sw*ci, -so*sw + co*cw*ci], [sw*si, cw*si]])
    P = np.einsum('kij,jk->ki', R.transpose(2, 0, 1), np.stack([x, y])) if False else np.stack([R[0, 0]*x + R[0, 1]*y, R[1, 0]*x + R[1, 1]*y, R[2, 0]*x + R[2, 1]*y], 1)
    Vv = np.stack([R[0, 0]*vx + R[0, 1]*vy, R[1, 0]*vx + R[1, 1]*vy, R[2, 0]*vx + R[2, 1]*vy], 1)
    return P, Vv

def sample_H(N, kind):
    # cumulative N(<H) power laws; returns N draws between Hmin and Hmax
    if kind == 'neo':   # NEOMOD-like: ~940 at H<17.75, slope 0.35 to H=22, 0.40 to H=25
        Hs = np.linspace(9, 25, 3201); logN = np.where(Hs < 22, np.log10(940) + 0.35*(Hs - 17.75), np.log10(940) + 0.35*4.25 + 0.40*(Hs - 22))
    else:
        Hs = np.linspace(10, 22, 2401); logN = np.log10(mba_norm) + 0.28*(Hs - 17.5)
    cdf = 10**logN; tot = cdf[-1]; cdf = cdf/tot
    return np.interp(rng.uniform(size=N), cdf, Hs), tot

def sample_orbits(N, kind):
    if kind == 'neo':
        a = np.exp(rng.normal(np.log(1.8), 0.35, 3*N)); e = rng.beta(2.2, 2.6, 3*N); inc = np.abs(rng.normal(0, 14, 3*N))*np.pi/180
        q = a*(1 - e); k = (q < 1.3) & (a > 0.6) & (a < 4.2) & (e < 0.98)
        a, e, inc = a[k][:N], e[k][:N], inc[k][:N]
    else:
        a = rng.uniform(2.1, 3.3, N); e = np.clip(rng.rayleigh(0.09, N), 0, 0.35); inc = rng.rayleigh(7, N)*np.pi/180
    return a, e, inc, rng.uniform(0, 2*np.pi, len(a)), rng.uniform(0, 2*np.pi, len(a)), rng.uniform(0, 2*np.pi, len(a))

def topo_lb(P, o):
    top = P - o; ra, de = c.ecl2radec(top)
    sk = SkyCoord(ra*u.deg, de*u.deg).transform_to(GeocentricTrueEcliptic())
    return sk.lon.deg, sk.lat.deg

# --- populations: keep objects near the box on some night ---
nm = np.array([np.median(T[nidx[n]]) for n in nights]); om = np.array([O[nidx[n]].mean(0) for n in nights])
def harvest(kind, total, batch, margin):
    keep = []; done = 0
    while done < total:
        nb = int(min(batch, total - done)); done += nb
        a, e, inc, Om, w, M = sample_orbits(nb, kind)
        P0, V0 = kep2state(a, e, inc, Om, w, M)
        H, _ = sample_H(len(a), kind)
        hit = np.zeros(len(a), bool)
        for k in range(len(nights)):
            P, _ = c.kepler_prop(P0, V0, np.full(len(a), nm[k] - tref)) if kind == 'mba' or True else None
            top = P - om[k]; un = top/np.linalg.norm(top, axis=1)[:, None]
            # quick angular prefilter against visit centres of that night
            cosd = un @ cen[nidx[nights[k]]].T
            hit |= (cosd.max(1) > np.cos(np.radians(R_FOV + margin)))
        keep.append(pd.DataFrame(dict(P0x=P0[hit, 0], P0y=P0[hit, 1], P0z=P0[hit, 2], V0x=V0[hit, 0], V0y=V0[hit, 1], V0z=V0[hit, 2], H=H[hit], a=a[hit], e=e[hit])))
    return pd.concat(keep, ignore_index=True)
_, nneo = sample_H(10, 'neo'); _, nmba = sample_H(10, 'mba')
NEO = harvest('neo', int(nneo*neo_os), 500000, 3.0); NEO['obj'] = ['N%07d' % i for i in range(len(NEO))]
MBA = harvest('mba', int(nmba), 1000000, 0.5); MBA['obj'] = ['M%07d' % i for i in range(len(MBA))]
print('NEO population', int(nneo), 'x', neo_os, '-> near box', len(NEO), '| MBA population', int(nmba), '-> near box', len(MBA))
pop = pd.concat([NEO, MBA], ignore_index=True)
P0 = pop[['P0x', 'P0y', 'P0z']].values; V0 = pop[['V0x', 'V0y', 'V0z']].values; H = pop.H.values
off = dict(u=-1.4, g=-0.3, r=0.2, i=0.3, z=0.3, y=0.3)
rows = []
for k in range(len(V)):
    P, Vel = c.kepler_prop(P0, V0, np.full(len(P0), T[k] - tref))
    for _ in range(2):   # light time: object at emission time t - rho/c
        rho = np.linalg.norm(P - O[k], axis=1)
        P, Vel = c.kepler_prop(P0, V0, T[k] - tref - rho/173.1446326846693)
    top = P - O[k]; rho = np.linalg.norm(top, axis=1); un = top/rho[:, None]
    ins = un @ cen[k] > np.cos(np.radians(R_FOV))
    if not ins.any(): continue
    j = np.where(ins)[0]; r = np.linalg.norm(P[j], axis=1); dd = rho[j]
    cosph = np.einsum('ij,ij->i', P[j], top[j])/(r*dd); ph = np.arccos(np.clip(cosph, -1, 1))
    th = np.tan(ph/2); phi1 = np.exp(-3.33*th**0.63); phi2 = np.exp(-1.87*th**1.22)
    Vmag = H[j] + 5*np.log10(r*dd) - 2.5*np.log10(0.85*phi1 + 0.15*phi2)
    m = Vmag - off[V['filter'][k]]
    # trailing loss (rate from relative velocity)
    vrel = Vel[j] - 0  # approx: object velocity minus observer velocity
    rate = np.linalg.norm(np.cross(un[j], Vel[j] - (O[min(k+1, len(V)-1)] - O[k])/max(T[min(k+1, len(V)-1)] - T[k], 1e-3)*0 ), axis=1)/dd*180/np.pi
    x = rate/24*30/V.seeingFwhmGeom[k]
    m = m + 1.25*np.log10(1 + 0.76*x**2)
    pdet = 0.9/(1 + np.exp((m - V.fiveSigmaDepth[k])/0.1))
    det = rng.uniform(size=len(j)) < pdet
    j, m = j[det], m[det]
    if len(j):
        snr = 5*10**(-0.4*(m - V.fiveSigmaDepth[k])); sig = np.sqrt(0.01**2 + (0.67*V.seeingFwhmGeom[k]/snr)**2)/3600
        ra, de = c.ecl2radec(top[j])
        de2 = de + rng.normal(0, sig); ra2 = ra + rng.normal(0, sig)/np.cos(np.radians(de))
        rows.append(pd.DataFrame(dict(obj=pop.obj.values[j], time=T[k], RA=ra2 % 360, DEC=de2, mag=m, visit=k, sigma_arcsec=sig*3600)))
    # false positives, 250 per deg^2 uniform in the footprint
    nfp = rng.poisson(250*np.pi*R_FOV**2)
    rr = np.radians(R_FOV)*np.sqrt(rng.uniform(size=nfp)); th_ = rng.uniform(0, 2*np.pi, nfp)
    ra0, de0 = np.radians(V.fieldRA[k]), np.radians(V.fieldDec[k])
    x_, y_ = rr*np.cos(th_), rr*np.sin(th_)
    rho_ = np.hypot(x_, y_); cc = np.arctan(rho_)
    dec_ = np.arcsin(np.cos(cc)*np.sin(de0) + y_*np.sin(cc)*np.cos(de0)/np.maximum(rho_, 1e-12))
    ra_ = ra0 + np.arctan2(x_*np.sin(cc), rho_*np.cos(de0)*np.cos(cc) - y_*np.sin(de0)*np.sin(cc))
    rows.append(pd.DataFrame(dict(obj='FD', time=T[k], RA=np.degrees(ra_) % 360, DEC=np.degrees(dec_), mag=np.nan, visit=k, sigma_arcsec=0.1)))
D = pd.concat(rows, ignore_index=True)
D['night'] = V.night.values[D.visit.values]
D[['x_obs', 'y_obs', 'z_obs']] = O[D.visit.values]
D['obsId'] = np.arange(len(D)); D['station'] = 0
D.to_csv(out, index=False)
# NEO info for evaluation
NEO_det = NEO[NEO.obj.isin(D.obj)].copy()
Pn = NEO_det[['P0x', 'P0y', 'P0z']].values
o_ref = O[np.argmin(np.abs(T - tref))]
NEO_det['rho_tref'] = np.linalg.norm(Pn - o_ref, axis=1); NEO_det['r_tref'] = np.linalg.norm(Pn, axis=1)
NEO_det['q'] = NEO_det.a*(1 - NEO_det.e)
NEO_det[['obj', 'q', 'a', 'e', 'H', 'rho_tref', 'r_tref']].to_csv(out.replace('.csv', '_neo_info.csv'), index=False)
k = D.obj.str[0]
print('detections', len(D), 'MBA', (k == 'M').sum(), 'NEO', (k == 'N').sum(), 'false', (D.obj == 'FD').sum(), 'tref', tref)
