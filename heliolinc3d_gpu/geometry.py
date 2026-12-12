"""Line-of-sight geometry, light-time and self-consistent radial motion (vectorised, backend agnostic)."""
import numpy as np
from .constants import GM, C_AU_DAY, OBLIQUITY_J2000_ARCSEC

_EPS = np.radians(OBLIQUITY_J2000_ARCSEC/3600)
_CE, _SE = np.cos(_EPS), np.sin(_EPS)


def radec_to_ecliptic_unit(xp, ra_deg, dec_deg):
    ra, dec = xp.radians(ra_deg), xp.radians(dec_deg)
    x, y, z = xp.cos(dec)*xp.cos(ra), xp.cos(dec)*xp.sin(ra), xp.sin(dec)
    return xp.stack([x, _CE*y + _SE*z, -_SE*y + _CE*z], axis=-1)


def icrf_to_ecliptic(xp, v):
    return xp.stack([v[..., 0], _CE*v[..., 1] + _SE*v[..., 2], -_SE*v[..., 1] + _CE*v[..., 2]], axis=-1)


def sphere_intercept(xp, u, o, r, root):
    """Topocentric range rho along unit vector u from observer o to the sphere |P| = r.
    root=+1: far intersection, root=-1: near intersection. Returns NaN where there is no
    intersection in front of the observer (callers drop those instead of passing NaN on)."""
    lo = xp.einsum('...i,...i->...', u, o)
    disc = lo*lo - (xp.einsum('...i,...i->...', o, o) - r*r)
    sq = xp.sqrt(xp.where(disc >= 0, disc, xp.nan))
    rho = -lo + root*sq
    return xp.where(rho > 0, rho, xp.nan)


def radial_state(xp, r0, rdot0, h, dt, nsteps=8):
    """(r, rdot) at t0+dt from the radial Kepler equation r'' = -GM/r^2 + h^2/r^3 (RK4, nsteps steps).
    h is the specific angular momentum; scalars or arrays broadcast against dt."""
    r = xp.broadcast_to(xp.asarray(r0, dtype=float), xp.asarray(dt).shape).copy()
    v = xp.broadcast_to(xp.asarray(rdot0, dtype=float), xp.asarray(dt).shape).copy()
    h2 = h*h
    s = dt/nsteps
    hs, s6 = 0.5*s, s/6

    def acc(rr):
        i2 = 1.0/(rr*rr)
        return i2*(h2/rr - GM)

    for _ in range(nsteps):
        k1v = acc(r)
        k2r = v + hs*k1v;  k2v = acc(r + hs*v)
        k3r = v + hs*k2v;  k3v = acc(r + hs*k2r)
        k4r = v + s*k3v;   k4v = acc(r + s*k3r)
        r = r + s6*(v + 2*k2r + 2*k3r + k4r)
        v = v + s6*(k1v + 2*k2v + 2*k3v + k4v)
    return r, v


def radial_motion(xp, r0, rdot0, h, dt, nsteps=8):
    """r(t0+dt) from the radial Kepler equation (see `radial_state`)."""
    return radial_state(xp, r0, rdot0, h, dt, nsteps)[0]


def radial_taylor(xp, r, rdot, h2, d):
    """Third-order Taylor step of the radial Kepler equation from (r, rdot) over a short time d [day].
    Used for light-time offsets and for the second detection of a tracklet (|d| <~ 0.1 d: error < 1e-12 au)."""
    ir = 1.0/r
    ir2 = ir*ir
    rdd = ir2*(h2*ir - GM)
    rddd = ir2*ir*(2*GM - 3*h2*ir)*rdot
    return r + d*(rdot + d*(0.5*rdd + d*rddd/6))


def project_from(xp, u, o, t, r_a, rdot_a, t_a, h2, root, light_time=True, lt_iter=2):
    """Heliocentric position of detections (u, o, t) on the hypothesis sphere, where the hypothesis'
    radial state (r_a, rdot_a) is known at an anchor time t_a close to t (same detection or same tracklet).
    With light_time, the object is placed at its emission time t' = t - rho/c, self-consistently.
    Returns (P, t_emit, rho)."""
    rr = radial_taylor(xp, r_a, rdot_a, h2, t - t_a)
    rho = sphere_intercept(xp, u, o, rr, root)
    te = t
    if light_time:
        for _ in range(lt_iter):
            te = t - rho/C_AU_DAY
            rr = radial_taylor(xp, r_a, rdot_a, h2, te - t_a)
            rho = sphere_intercept(xp, u, o, rr, root)
        te = t - rho/C_AU_DAY
    return o + rho[..., None]*u, te, rho


def project(xp, u, o, t, r0, rdot0, h, tref, root, light_time=True, lt_iter=2):
    """Heliocentric position of a detection under hypothesis (r0, rdot0 at tref) and angular momentum h.
    With light_time, the object is placed at its emission time t' = t - rho/c, self-consistently.
    Returns (P, t_emit, rho)."""
    ra, rda = radial_state(xp, r0, rdot0, h, t - tref)
    return project_from(xp, u, o, t, ra, rda, t, h*h, root, light_time, lt_iter)
