"""Shared pieces for the (r, rdot) vs (rho, rhodot) vs hybrid linking comparison."""
import numpy as np, pandas as pd, scipy.interpolate as spi, scipy.spatial as sc
GM = 0.01720209895**2
DEG = np.pi/180
EPS = 84381.448/3600*DEG
CE, SE = np.cos(EPS), np.sin(EPS)

def radec2ecl(ra, dec):
    ra, dec = ra*DEG, dec*DEG
    x, y, z = np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)
    return np.stack([x, CE*y + SE*z, -SE*y + CE*z], -1)

def ecl2radec(v):
    x, y, z = v[..., 0], CE*v[..., 1] - SE*v[..., 2], SE*v[..., 1] + CE*v[..., 2]
    n = np.sqrt(x*x + y*y + z*z)
    return (np.arctan2(y, x)/DEG) % 360, np.arcsin(z/n)/DEG

def kepler_prop(x, v, dt, iters=30):
    """Vectorised 2-body propagation of bound orbits (f and g functions, Newton on delta-E)."""
    r0 = np.linalg.norm(x, axis=1); v2 = np.einsum('ij,ij->i', v, v)
    a = 1.0/(2.0/r0 - v2/GM)
    n = np.sqrt(GM/a**3)
    sig = np.einsum('ij,ij->i', x, v)/np.sqrt(GM*a)
    M = n*dt
    E = M.copy()
    for _ in range(iters):
        f = E + sig*(1 - np.cos(E)) - (1 - r0/a)*np.sin(E) - M
        fp = 1 + sig*np.sin(E) - (1 - r0/a)*np.cos(E)
        E = E - f/fp
    F = 1 - a/r0*(1 - np.cos(E))
    G = dt - (E - np.sin(E))/n
    xp = F[:, None]*x + G[:, None]*v
    r = np.linalg.norm(xp, axis=1)
    Fd = -np.sqrt(GM*a)/(r*r0)*np.sin(E)
    Gd = 1 - a/r*(1 - np.cos(E))
    vp = Fd[:, None]*x + Gd[:, None]*v
    return xp, vp

def load(path):
    df = pd.read_csv(path)
    ut = df.drop_duplicates('time').sort_values('time')
    obs = spi.interp1d(ut.time.values, ut[['x_obs', 'y_obs', 'z_obs']].values.T, kind='cubic', fill_value='extrapolate')
    return df, ut, obs

def make_tracklets(df, dtmin=5/1440, dtmax=2/24, ratemax=3.0, ratemin=1e-3):
    """One-time, hypothesis-independent tracklets (pairs) per night, paper limits: 5 min-2 h, 1e-3..3 deg/day."""
    u = radec2ecl(df.RA.values, df.DEC.values); t = df.time.values; night = df.night.values
    out = []
    for n in np.unique(night):
        idx = np.where(night == n)[0]
        R = 2*np.sin(ratemax*DEG*dtmax/2)
        p = sc.cKDTree(u[idx]).query_pairs(R, output_type='ndarray')
        p = idx[p]
        dt = t[p[:, 1]] - t[p[:, 0]]
        sw = dt < 0; p[sw] = p[sw][:, ::-1]; dt = np.abs(dt)
        ang = 2*np.arcsin(np.linalg.norm(u[p[:, 1]] - u[p[:, 0]], axis=1)/2)/DEG
        rate = ang/np.maximum(dt, 1e-12)
        m = (dt >= dtmin) & (dt <= dtmax) & (rate <= ratemax) & (rate >= ratemin)
        out.append(p[m])
    return np.vstack(out)
