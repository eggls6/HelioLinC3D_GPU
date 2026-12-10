"""Fixed-radius DBSCAN on a uniform grid hash. Pure array ops (sort, searchsorted, repeat, sparse
connected components), so the same code runs on NumPy/SciPy and CuPy/cupyx."""
import numpy as np


def _host(xp, a):
    return a.get() if hasattr(a, 'get') else a


def _expand(xp, lo, cnt):
    """For ranges [lo, lo+cnt) return (owner index, element index) of every element."""
    total = int(cnt.sum())
    if total == 0:
        e = xp.zeros(0, dtype=xp.int64)
        return e, e
    owner = xp.repeat(xp.arange(len(cnt), dtype=xp.int64), cnt)
    start = xp.cumsum(cnt) - cnt
    elem = lo[owner] + (xp.arange(total, dtype=xp.int64) - start[owner])
    return owner, elem


def neighbour_pairs(xp, X, eps, chunk=2_000_000, max_pairs=30_000_000):
    """All pairs (i<j) with |X_i - X_j| < eps. The grid (cell size eps) is built on the 3 columns with the
    largest spread, which keeps the number of candidate pairs per cell small; the distance uses all columns."""
    n = X.shape[0]
    if n < 2:
        e = xp.zeros(0, dtype=xp.int64)
        return e, e
    dims = [int(d) for d in np.argsort(np.asarray(_host(xp, X.std(axis=0))))[-3:]]
    cell = xp.floor(X[:, dims]/eps).astype(xp.int64)
    cell = cell - cell.min(axis=0) + 1
    B = 1 << 21
    key = (cell[:, 0]*B + cell[:, 1])*B + cell[:, 2]
    order = xp.argsort(key)
    ks = key[order]
    Xs = X[order]                              # sorted copy: one gather instead of two per candidate
    out_i, out_j = [], []
    kept = 0
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for a, b, c in offs:
        if (a, b, c) < (0, 0, 0):
            continue                          # half of the stencil; i<j handled below for (0,0,0)
        nk = ks + (a*B + b)*B + c
        lo = xp.searchsorted(ks, nk, side='left')
        hi = xp.searchsorted(ks, nk, side='right')
        cnt = hi - lo
        # process in chunks of points to bound memory
        cum = xp.cumsum(cnt)
        total = int(cum[-1]) if n else 0
        if total == 0:
            continue
        nchunks = max(1, -(-total//chunk))
        bounds = [0] + [int(xp.searchsorted(cum, k*chunk)) for k in range(1, nchunks)] + [n]
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            ow, el = _expand(xp, lo[s:e], cnt[s:e])
            pi = ow + s
            if (a, b, c) == (0, 0, 0):
                m = el > pi
                pi, el = pi[m], el[m]
            d = Xs[pi] - Xs[el]
            m = xp.einsum('ij,ij->i', d, d) < eps*eps
            out_i.append(order[pi[m]]); out_j.append(order[el[m]])
            kept += int(m.sum())
            if kept > max_pairs:
                raise MemoryError(f'more than {max_pairs} neighbour pairs: degenerate clustering (radius too large for this hypothesis)')
    if not out_i:
        e = xp.zeros(0, dtype=xp.int64)
        return e, e
    return xp.concatenate(out_i), xp.concatenate(out_j)


def dbscan(backend, X, eps, min_samples=3):
    """DBSCAN labels (-1 = noise). Core points match sklearn exactly; a border point reachable from
    several clusters is assigned to one of them (as in sklearn, order dependent)."""
    xp = backend.xp
    n = X.shape[0]
    labels = -xp.ones(n, dtype=xp.int64)
    if n == 0:
        return labels
    i, j = neighbour_pairs(xp, X, eps)
    deg = xp.bincount(i, minlength=n) + xp.bincount(j, minlength=n) + 1
    core = deg >= min_samples
    if not bool(core.any()):
        return labels
    cc = core[i] & core[j]
    ci, cj = i[cc], j[cc]
    w = xp.ones(len(ci), dtype=xp.float32)
    g = backend.sparse.coo_matrix((w, (ci, cj)), shape=(n, n)).tocsr()
    _, comp = backend.csgraph.connected_components(g, directed=False)
    comp = xp.asarray(comp)
    labels = xp.where(core, comp, -1)
    # border points: attach to the component of a core neighbour
    bi = xp.concatenate([i[core[j] & ~core[i]], j[core[i] & ~core[j]]])
    bc = xp.concatenate([j[core[j] & ~core[i]], i[core[i] & ~core[j]]])
    labels[bi] = comp[bc]
    # relabel to 0..k-1
    used = labels >= 0
    if bool(used.any()):
        u, inv = xp.unique(labels[used], return_inverse=True)
        labels[used] = inv
    return labels
