"""Vectorised universal-variable two-body propagation (all conic types), backend agnostic."""
from .constants import GM


def _stumpff(xp, z):
    """Stumpff functions C(z), S(z) for all signs of z (one square root, series near zero)."""
    az = xp.abs(z)
    small = az < 1e-8
    sz = xp.sqrt(xp.where(small, 1.0, az))
    zz = xp.where(small, 1.0, az)
    pos = z > 0
    c_pos = (1 - xp.cos(sz))/zz
    s_pos = (sz - xp.sin(sz))/(zz*sz)
    c_neg = (xp.cosh(sz) - 1)/zz
    s_neg = (xp.sinh(sz) - sz)/(zz*sz)
    C = xp.where(pos, c_pos, c_neg)
    S = xp.where(pos, s_pos, s_neg)
    C = xp.where(small, 0.5 - z/24, C)
    S = xp.where(small, 1/6 - z/120, S)
    return C, S


def propagate(xp, x, v, dt, mu=GM, iters=12, tol=1e-13):
    """Propagate states (x, v) [au, au/day] by dt [day]. Laguerre-Conway iteration on the universal anomaly,
    stopping early once every update is below `tol` (at most `iters` iterations)."""
    r0 = xp.sqrt(xp.sum(x*x, axis=-1))
    v2 = xp.sum(v*v, axis=-1)
    sqmu = mu**0.5
    vr0 = xp.sum(x*v, axis=-1)/r0
    alpha = 2.0/r0 - v2/mu
    chi = sqmu*xp.abs(alpha)*dt
    chi = xp.where(xp.abs(alpha) > 1e-12, chi, sqmu*dt/r0)
    for it in range(iters):
        z = alpha*chi*chi
        C, S = _stumpff(xp, z)
        F = r0*vr0/sqmu*chi*chi*C + (1 - alpha*r0)*chi**3*S + r0*chi - sqmu*dt
        dF = r0*vr0/sqmu*chi*(1 - alpha*chi*chi*S) + (1 - alpha*r0)*chi*chi*C + r0
        d2F = r0*vr0/sqmu*(1 - alpha*chi*chi*C) + (1 - alpha*r0)*chi*(1 - alpha*chi*chi*S)
        n = 5.0  # Laguerre-Conway
        den = dF + xp.sign(dF)*xp.sqrt(xp.abs((n - 1)**2*dF*dF - n*(n - 1)*F*d2F))
        step = n*F/den
        chi = chi - step
        if it >= 2 and (step.size == 0 or float(xp.max(xp.abs(step))) < tol):   # CuPy max fails on empty
            break
    z = alpha*chi*chi
    C, S = _stumpff(xp, z)
    f = 1 - chi*chi/r0*C
    g = dt - chi**3/sqmu*S
    xn = f[..., None]*x + g[..., None]*v
    r = xp.sqrt(xp.sum(xn*xn, axis=-1))
    fd = sqmu/(r*r0)*(alpha*chi**3*S - chi)
    gd = 1 - chi*chi/r*C
    vn = fd[..., None]*x + gd[..., None]*v
    return xn, vn
