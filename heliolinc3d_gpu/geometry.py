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


def radial_state_sundman(xp, r0, rdot0, h, dt, iters=60, tol=1e-13):
    """Exact (r, rdot) at t0+dt of the radial Kepler equation r'' = -GM/r^2 + h^2/r^3, by Sundman regularisation.

    With dt = r ds and the energy E = rdot^2/2 + h^2/(2 r^2) - GM/r, the radial equation becomes the linear
    oscillator d^2r/ds^2 + beta r = GM with beta = -2E, whose solution with the Stumpff functions
    c_k(x) of x = beta s^2 is

        r(s) = r0 c0 + r0 rdot0 s c1 + GM s^2 c2,
        t(s) - t0 = r0 s c1 + r0 rdot0 s^2 c2 + GM s^3 c3,

    valid for all signs of E. The time equation is solved for s by Laguerre-Conway iteration (n = 5; first and
    second derivatives r(s) and dr/ds) from s = dt/r0, until every update is below `tol` (relative) or after
    `iters` iterations. The result is exact up to rounding for any dt. Rows that do not converge (relative
    residual of the time equation above 1e-10) come back as NaN, which callers drop. h enters only through E.
    """
    from .propagate import _stumpff, _chi_start
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):   # NumPy only; CuPy does not warn
        dt = xp.asarray(dt, dtype=float)
        r0 = xp.broadcast_to(xp.asarray(r0, dtype=float), dt.shape)
        v0 = xp.broadcast_to(xp.asarray(rdot0, dtype=float), dt.shape)
        h = xp.broadcast_to(xp.asarray(h, dtype=float), dt.shape)
        beta = 2*GM/r0 - v0*v0 - h*h/(r0*r0)               # -2E
        sig = r0*v0                                         # dr/ds at s = 0
        mu1 = GM - beta*r0                                   # d2r/ds2 at s = 0 is mu1

        def terms(s):
            z = beta*s*s
            C, S = _stumpff(xp, z)                           # c2, c3
            c0 = 1 - z*C
            c1 = 1 - z*S
            r = r0*c0 + sig*s*c1 + GM*s*s*C
            T = r0*s*c1 + sig*s*s*C + GM*s*s*s*S - dt
            rp = sig*c0 + mu1*s*c1                         # dr/ds
            return T, r, rp
        # start: s = dt/r0 (good for arcs short compared with the period); for hyperbolic rows also the
        # logarithmic estimate of Vallado (Algorithm 8) via the universal anomaly chi = sqrt(GM) s, whichever
        # leaves the smaller residual of the time equation
        s = dt/r0
        hyp = beta < -1e-12*GM
        if bool(hyp.any()):
            s2 = _chi_start(xp, r0, v0, beta/GM, dt, GM**0.5)/GM**0.5
            better = hyp & xp.isfinite(s2) & (xp.abs(terms(s2)[0]) < xp.abs(terms(s)[0]))
            s = xp.where(better, s2, s)
        n = 5.0
        for it in range(iters):
            T, r, rp = terms(s)
            den = r + xp.sign(r)*xp.sqrt(xp.abs((n - 1)**2*r*r - n*(n - 1)*T*rp))
            step = n*T/den
            step = xp.where(xp.isfinite(step), step, 0.0)
            s = s - step
            if it >= 1 and (step.size == 0 or float(xp.max(xp.abs(step)/(1.0 + xp.abs(s)))) < tol):
                break
        T, r, rp = terms(s)
        ok = xp.isfinite(r) & xp.isfinite(rp) & (r > 0) & (xp.abs(T) <= 1e-10*(xp.abs(dt) + r0))
        r = xp.where(ok, r, xp.nan)
        rdot = xp.where(ok, rp/r, xp.nan)
    return r, rdot


#: smallest step of `radial_state` with method 'rk4' when steps are scaled to the window [day]; 8 steps over
#: the 7 days of half a 14-night window (error < 1e-8 au on the default hypothesis grid, see the paper)
RK4_MAX_STEP = 0.875


def rk4_steps_for(half_span, minimum=8):
    """RK4 steps that keep each step at most `RK4_MAX_STEP` days for offsets up to `half_span` days from t_ref."""
    return max(int(minimum), int(np.ceil(float(half_span)/RK4_MAX_STEP)))


def radial_solve(xp, r0, rdot0, h, dt, method='sundman', nsteps=8):
    """(r, rdot) at t0+dt of the radial Kepler equation: 'sundman' (exact, `radial_state_sundman`) or 'rk4'
    (`radial_state` with `nsteps` fixed steps)."""
    if method == 'sundman':
        return radial_state_sundman(xp, r0, rdot0, h, dt)
    if method == 'rk4':
        return radial_state(xp, r0, rdot0, h, dt, nsteps)
    raise ValueError(f"radial method must be 'sundman' or 'rk4', not {method!r}")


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


def project(xp, u, o, t, r0, rdot0, h, tref, root, light_time=True, lt_iter=2, method='sundman', nsteps=8):
    """Heliocentric position of a detection under hypothesis (r0, rdot0 at tref) and angular momentum h.
    With light_time, the object is placed at its emission time t' = t - rho/c, self-consistently.
    Returns (P, t_emit, rho)."""
    ra, rda = radial_solve(xp, r0, rdot0, h, t - tref, method, nsteps)
    return project_from(xp, u, o, t, ra, rda, t, h*h, root, light_time, lt_iter)
