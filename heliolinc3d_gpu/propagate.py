"""Vectorised universal-variable two-body propagation (all conic types), backend agnostic."""
import numpy as np

from .constants import GM

# cosh and sinh overflow float64 above ~710; the hyperbolic Stumpff branch is evaluated at most here.
_SZ_MAX = 700.0


def _stumpff(xp, z):
    """Stumpff functions C(z), S(z) for all signs of z (one square root, series near zero).

    Both branches are evaluated for every element (array `where`), so the argument of the hyperbolic branch is
    capped at `_SZ_MAX`: no overflow for elements that take the elliptic branch, and finite (saturated) values
    for hyperbolic elements far outside any physical range, which `propagate` then flags.
    """
    az = xp.abs(z)
    small = az < 1e-8
    sz = xp.sqrt(xp.where(small, 1.0, az))
    zz = xp.where(small, 1.0, az)
    pos = z > 0
    c_pos = (1 - xp.cos(sz))/zz
    s_pos = (sz - xp.sin(sz))/(zz*sz)
    sh = xp.minimum(sz, _SZ_MAX)
    c_neg = (xp.cosh(sh) - 1)/zz
    s_neg = (xp.sinh(sh) - sh)/(zz*sz)
    C = xp.where(pos, c_pos, c_neg)
    S = xp.where(pos, s_pos, s_neg)
    C = xp.where(small, 0.5 - z/24, C)
    S = xp.where(small, 1/6 - z/120, S)
    return C, S


def _kepler_F(xp, chi, r0, vr0, alpha, dt, sqmu):
    """Universal Kepler equation F(chi) = 0 and the Stumpff values at chi."""
    z = alpha*chi*chi
    C, S = _stumpff(xp, z)
    F = r0*vr0/sqmu*chi*chi*C + (1 - alpha*r0)*chi**3*S + r0*chi - sqmu*dt
    return F, z, C, S


def _chi_start(xp, r0, vr0, alpha, dt, sqmu):
    """Starting universal anomaly. Ellipses: sqrt(mu)*alpha*dt. Hyperbolas: the better (smaller |F|) of
    sqrt(mu)*|alpha|*dt and the logarithmic estimate of Vallado (Algorithm 8). The first is good near parabolic
    orbits but far too large for strongly hyperbolic ones, where it drove cosh into overflow; the second is
    good there. Near-parabolic rows (|alpha| < 1e-12) start at sqrt(mu)*dt/r0."""
    hyp = alpha < -1e-12
    chi = sqmu*xp.abs(alpha)*dt
    chi = xp.where(xp.abs(alpha) > 1e-12, chi, sqmu*dt/r0)
    sgn = xp.where(dt >= 0, 1.0, -1.0)
    sa = xp.sqrt(-1.0/xp.where(hyp, alpha, -1.0))              # sqrt(-a) for hyperbolic rows
    num = -2.0*sqmu*sqmu*alpha*dt
    den = r0*vr0 + sgn*sqmu*sa*(1 - alpha*r0)
    arg = num/xp.where(den == 0, 1.0, den)
    okh = hyp & (den != 0) & (arg > 0)
    chi_h = sgn*sa*xp.log(xp.where(okh, arg, 1.0))
    F1 = xp.abs(_kepler_F(xp, chi, r0, vr0, alpha, dt, sqmu)[0])
    F2 = xp.abs(_kepler_F(xp, chi_h, r0, vr0, alpha, dt, sqmu)[0])
    better = okh & xp.isfinite(F2) & ~(F1 <= F2)
    return xp.where(better, chi_h, chi)


def propagate(xp, x, v, dt, mu=GM, iters=12, tol=1e-13, return_ok=False):
    """Propagate states (x, v) [au, au/day] by dt [day]. Laguerre-Conway iteration on the universal anomaly,
    stopping early once every update is below `tol` (at most `iters` iterations).

    Rows that do not converge (relative Kepler-equation residual above 1e-8, or non-finite numbers) come back
    as NaN, without floating-point warnings. In practice these are absurd trial states, e.g. hyperbolic orbits
    at hundreds of km/s proposed by a wild least-squares step. With `return_ok=True` the boolean mask of good
    rows is returned as a third value.
    """
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):   # NumPy only; CuPy does not warn
        r0 = xp.sqrt(xp.sum(x*x, axis=-1))
        v2 = xp.sum(v*v, axis=-1)
        sqmu = mu**0.5
        vr0 = xp.sum(x*v, axis=-1)/r0
        alpha = 2.0/r0 - v2/mu
        chi = _chi_start(xp, r0, vr0, alpha, dt, sqmu)
        n = 5.0  # Laguerre-Conway
        for it in range(iters):
            F, z, C, S = _kepler_F(xp, chi, r0, vr0, alpha, dt, sqmu)
            dF = r0*vr0/sqmu*chi*(1 - alpha*chi*chi*S) + (1 - alpha*r0)*chi*chi*C + r0
            d2F = r0*vr0/sqmu*(1 - alpha*chi*chi*C) + (1 - alpha*r0)*chi*(1 - alpha*chi*chi*S)
            den = dF + xp.sign(dF)*xp.sqrt(xp.abs((n - 1)**2*dF*dF - n*(n - 1)*F*d2F))
            step = n*F/den
            step = xp.where(xp.isfinite(step), step, 0.0)       # diverged rows stay put and are flagged below
            chi = chi - step
            if it >= 2 and (step.size == 0 or float(xp.max(xp.abs(step))) < tol):   # CuPy max fails on empty
                break
        F, z, C, S = _kepler_F(xp, chi, r0, vr0, alpha, dt, sqmu)
        scale = r0*(xp.abs(chi) + 1e-4*xp.sqrt(r0)) + sqmu*xp.abs(dt)
        ok = xp.isfinite(F) & (xp.abs(F) <= 1e-8*scale) & ((z >= 0) | (xp.sqrt(xp.abs(z)) < _SZ_MAX))
        f = 1 - chi*chi/r0*C
        g = dt - chi**3/sqmu*S
        xn = f[..., None]*x + g[..., None]*v
        r = xp.sqrt(xp.sum(xn*xn, axis=-1))
        fd = sqmu/(r*r0)*(alpha*chi**3*S - chi)
        gd = 1 - chi*chi/r*C
        vn = fd[..., None]*x + gd[..., None]*v
        ok &= xp.isfinite(xn).all(axis=-1) & xp.isfinite(vn).all(axis=-1)
        xn = xp.where(ok[..., None], xn, xp.nan)
        vn = xp.where(ok[..., None], vn, xp.nan)
    if return_ok:
        return xn, vn, ok
    return xn, vn
