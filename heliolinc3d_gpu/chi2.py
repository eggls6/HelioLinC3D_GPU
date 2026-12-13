"""Batched least-squares refinement and chi^2 ranking of candidate linkages (all clusters at once).
Levenberg-Marquardt on the 6-D state at t_ref, two-body motion with light-time, per-detection
station positions. Normal equations are accumulated per cluster with bincount. Clusters drop out of the
computation as soon as they have converged."""
import numpy as np

from .backend import bincount
from .propagate import propagate
from .constants import GM, C_AU_DAY


def _predict(xp, S, ci, t, o, tref, lt_iter=2):
    """Predicted unit line of sight. One Kepler propagation to the observation time; the light-time
    offset tau = rho/c is then applied with a second-order Taylor step (error ~ jerk*tau^3 < 1e-11 au)."""
    x, v = S[ci, :3], S[ci, 3:]
    P0, V0 = propagate(xp, x, v, t - tref)         # NaN where a trial state does not propagate
    with np.errstate(over='ignore', invalid='ignore'):   # finite but absurd trial states; NumPy only
        r = xp.sqrt(xp.sum(P0*P0, axis=1))
        A0 = -GM*P0/(r*r*r)[:, None]
        P = P0
        for _ in range(lt_iter):
            tau = xp.sqrt(xp.sum((P - o)**2, axis=1))/C_AU_DAY
            P = P0 - tau[:, None]*V0 + (0.5*tau*tau)[:, None]*A0
        d = P - o
        return d/xp.sqrt(xp.sum(d*d, axis=1))[:, None]


def _residuals(xp, S, ci, t, o, e1, e2, sig, tref):
    up = _predict(xp, S, ci, t, o, tref)
    return xp.stack([xp.sum(up*e1, axis=1)/sig, xp.sum(up*e2, axis=1)/sig], axis=1)


def refine(xp, S0, ci, u, t, o, sig, tref, iters=100, lam0=1e-6, rtol=1e-7, callback=None):
    """Levenberg-Marquardt refinement of many candidate orbits at once.

    Args:
        S0: (K, 6) initial states at tref [au, au/day].
        ci: (m,) cluster index of each member detection.
        u: (m, 3) observed unit vectors; t: (m,) times; o: (m, 3) observer positions.
        sig: (m,) astrometric 1-sigma [rad].
        iters: maximum iterations.
        rtol: a cluster stops iterating once an accepted step lowers its chi^2 by less than this fraction.
        callback: optional function(iteration, iters, n_active) called after every iteration (progress display).

    Returns:
        refined states (K, 6), chi2 (K,), dof (K,).
    """
    K = S0.shape[0]
    z = xp.zeros_like(u); z[:, 2] = 1.0
    e1 = xp.cross(z, u); e1 /= xp.sqrt(xp.sum(e1*e1, axis=1))[:, None]
    e2 = xp.cross(u, e1)
    S = S0.copy()
    r_all = _residuals(xp, S, ci, t, o, e1, e2, sig, tref)
    chi = bincount(xp, ci, weights=xp.sum(r_all*r_all, axis=1), minlength=K)
    lam = xp.full(K, lam0)
    act = xp.isfinite(chi)
    need = act.copy()                                     # clusters whose Jacobian must be (re)built
    A = xp.zeros((K, 6, 6)); b = xp.zeros((K, 6))
    step = xp.array([1e-7, 1e-7, 1e-7, 1e-9, 1e-9, 1e-9])
    eye = xp.eye(6)[None]
    for it in range(iters):
        # normal equations only for clusters that moved; a rejected step re-uses them with larger lambda
        rows = xp.nonzero(need[ci])[0]
        if rows.size:
            cr, r = ci[rows], r_all[rows]
            J = xp.empty((rows.size, 2, 6))
            for p in range(6):
                Sp = S.copy(); Sp[:, p] += step[p]
                J[:, :, p] = (_residuals(xp, Sp, cr, t[rows], o[rows], e1[rows], e2[rows], sig[rows], tref) - r)/step[p]
            JTJ = xp.einsum('mip,miq->mpq', J, J).reshape(rows.size, 36)
            JTr = xp.einsum('mip,mi->mp', J, r)
            An = xp.stack([bincount(xp, cr, weights=JTJ[:, k], minlength=K) for k in range(36)], axis=1).reshape(K, 6, 6)
            bn = xp.stack([bincount(xp, cr, weights=JTr[:, k], minlength=K) for k in range(6)], axis=1)
            A = xp.where(need[:, None, None], An, A); b = xp.where(need[:, None], bn, b)
        rows = xp.nonzero(act[ci])[0]
        if rows.size == 0:
            if callback is not None:
                callback(iters, iters, 0)
            break
        cr = ci[rows]
        D = xp.diagonal(A, axis1=1, axis2=2)
        Al = A + lam[:, None, None]*eye*xp.maximum(D, 1e-30)[:, :, None]
        Al = xp.where(act[:, None, None], Al, eye)            # inactive clusters: harmless identity
        dS = -xp.linalg.solve(Al, b[:, :, None])[:, :, 0]
        dS = xp.where(xp.isfinite(dS) & act[:, None], dS, 0.0)
        Sn = S + dS
        rn = _residuals(xp, Sn, cr, t[rows], o[rows], e1[rows], e2[rows], sig[rows], tref)
        chin = bincount(xp, cr, weights=xp.sum(rn*rn, axis=1), minlength=K)
        good = act & xp.isfinite(chin) & (chin < chi)
        conv = good & (chi - chin < rtol*chi)
        S = xp.where(good[:, None], Sn, S)
        r_all[rows] = xp.where(good[cr][:, None], rn, r_all[rows])
        chi = xp.where(good, chin, chi)
        lam = xp.where(good, lam/10, lam*10)
        act = act & ~conv & (lam < 1e12)
        need = good & act
        if callback is not None:
            callback(it + 1, iters, int(act.sum()))
    m = bincount(xp, ci, minlength=K)
    return S, chi, 2*m - 6
