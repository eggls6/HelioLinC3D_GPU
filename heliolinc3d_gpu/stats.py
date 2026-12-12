"""Segmented per-cluster statistics (trimmed mean, variance) with sort + bincount; backend agnostic."""
from .backend import bincount


def trimmed_mean_var(xp, X, lab, ncl, trim=0.25):
    """Per-cluster trimmed mean (dropping `trim` of each tail per dimension) and sample variance.
    X: (n,d) values of members, lab: (n,) cluster index 0..ncl-1."""
    n, d = X.shape
    cnt = bincount(xp, lab, minlength=ncl)
    start = xp.cumsum(cnt) - cnt
    mean = xp.zeros((ncl, d)); var = xp.zeros((ncl, d))
    for k in range(d):
        o = xp.lexsort(xp.stack([X[:, k], lab]))
        ls, xs = lab[o], X[o, k]
        rank = xp.arange(n) - start[ls]
        lo = xp.floor(trim*cnt[ls]); hi = cnt[ls] - lo
        keep = (rank >= lo) & (rank < hi)
        s = bincount(xp, ls[keep], weights=xs[keep], minlength=ncl)
        c = bincount(xp, ls[keep], minlength=ncl)
        mean[:, k] = s/xp.maximum(c, 1)
        m1 = bincount(xp, lab, weights=X[:, k], minlength=ncl)/xp.maximum(cnt, 1)
        m2 = bincount(xp, lab, weights=(X[:, k] - m1[lab])**2, minlength=ncl)
        var[:, k] = m2/xp.maximum(cnt - 1, 1)
    return mean, var, cnt
