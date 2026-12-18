"""Fixed-radius DBSCAN on a uniform grid hash. Pure array ops (sort, searchsorted, repeat, connected
components), so the same code runs on NumPy/SciPy and CuPy/cupyx."""
from .backend import bincount
import numpy as np


def _host(xp, a):
    return a.get() if hasattr(a, 'get') else a


def _expand(xp, lo, cnt):
    """For ranges [lo, lo+cnt) return (owner index, element index) of every element."""
    total = int(cnt.sum())
    if total == 0:
        e = xp.zeros(0, dtype=xp.int64)
        return e, e
    # owner of element k: first range whose cumulative count exceeds k (CuPy's repeat takes no array counts)
    cum = xp.cumsum(cnt)
    k = xp.arange(total, dtype=xp.int64)
    owner = xp.searchsorted(cum, k, side='right').astype(xp.int64)
    elem = lo[owner] + (k - (cum - cnt)[owner])
    return owner, elem


def _grid_keys(xp, X, eps, groups=None):
    """Sort keys of the eps-grid cells of X and the key offsets of the 13+1 forward stencil cells.

    Without `groups`, the grid is on the 3 columns with the largest spread and the cell coordinates are packed
    into 21 bits each. With `groups` (dense ids 0..G-1, one per point), the group id becomes the leading part of
    the key, so neighbour pairs never join two groups; cell coordinates are taken relative to one point of each
    group and packed with just enough room for their span. Returns None if that does not fit 62 bits."""
    if groups is None:
        dims = [int(d) for d in np.argsort(np.asarray(_host(xp, X.std(axis=0))))[-3:]]
        cell = xp.floor(X[:, dims]/eps).astype(xp.int64)
        cell = cell - cell.min(axis=0) + 1
        S = (1 << 21,)*3
        key = (cell[:, 0]*S[1] + cell[:, 1])*S[2] + cell[:, 2]
    else:
        n = X.shape[0]
        G = int(groups.max()) + 1
        it = xp.int32 if n < 2**31 else xp.int64
        ref = xp.full(G, n, dtype=it)                            # first point of every group
        _scatter_min(xp, ref, groups, xp.arange(n, dtype=it))
        ref = ref.astype(xp.int64)[groups]
        R = X - X[ref]                                           # spread inside the groups decides the grid
        dims = [int(d) for d in np.argsort(np.asarray(_host(xp, R.std(axis=0))))[-3:]]
        cell = xp.floor(X[:, dims]/eps).astype(xp.int64)
        cell = cell - cell[ref]
        lo = cell.min(axis=0); hi = cell.max(axis=0)
        span = np.asarray(_host(xp, hi - lo)).astype(np.int64)
        cell = cell - lo + 1
        S = tuple(int(v) + 3 for v in span)
        if G*S[0]*S[1]*S[2] >= 1 << 62:
            return None
        key = ((groups.astype(xp.int64)*S[0] + cell[:, 0])*S[1] + cell[:, 1])*S[2] + cell[:, 2]
    offs = [(a*S[1] + b)*S[2] + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) >= (0, 0, 0)]
    return key, offs


def neighbour_pairs(xp, X, eps, chunk=2_000_000, max_pairs=30_000_000, groups=None):
    """All pairs (i<j) with |X_i - X_j| < eps. The grid (cell size eps) is built on the 3 columns with the
    largest spread, which keeps the number of candidate pairs per cell small; the distance uses all columns.

    With `groups` ((n,) dense integer ids 0..G-1), only pairs inside one group are returned: many independent
    point sets are searched in one pass (used to re-cluster all conflicted clusters at once)."""
    n = X.shape[0]
    if n < 2:
        e = xp.zeros(0, dtype=xp.int64)
        return e, e
    gk = _grid_keys(xp, X, eps, groups)
    if gk is None:                           # spans too large to pack with group ids: one group at a time
        g_h = np.asarray(_host(xp, groups))
        out_i, out_j = [], []
        for g in np.unique(g_h):
            idx = xp.asarray(np.flatnonzero(g_h == g))
            a, b = neighbour_pairs(xp, X[idx], eps, chunk, max_pairs)
            out_i.append(idx[a]); out_j.append(idx[b])
        return xp.concatenate(out_i), xp.concatenate(out_j)
    key, offs = gk
    order = xp.argsort(key)
    ks = key[order]
    Xs = X[order]                              # sorted copy: one gather instead of two per candidate
    out_i, out_j = [], []
    kept = 0
    for off in offs:                          # half of the stencil; i<j handled below for offset 0
        nk = ks + off
        lo = xp.searchsorted(ks, nk, side='left')
        hi = xp.searchsorted(ks, nk, side='right')
        cnt = hi - lo
        # process in chunks of points to bound memory
        cum = xp.cumsum(cnt)
        total = int(cum[-1]) if n else 0
        if total == 0:
            continue
        nchunks = max(1, -(-total//chunk))
        bounds = [0, n]
        if nchunks > 1:
            # CuPy 13 searchsorted only takes an ndarray for v (no Python or NumPy scalars)
            cuts = xp.asarray(np.arange(1, nchunks, dtype=np.int64)*chunk, dtype=cum.dtype)
            bounds = [0] + [int(v) for v in np.asarray(_host(xp, xp.searchsorted(cum, cuts)))] + [n]
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            ow, el = _expand(xp, lo[s:e], cnt[s:e])
            pi = ow + s
            if off == 0:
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


def _scatter_min(xp, a, idx, val):
    """a[idx] = min(a[idx], val) with repeated indices (NumPy ufunc.at, or cupyx.scatter_min)."""
    if xp is np:
        np.minimum.at(a, idx, val)
    else:
        import cupyx
        cupyx.scatter_min(a, idx, val)


def edge_components(xp, n, i, j):
    """Connected components of an undirected graph given by edges (i, j), with array operations only.

    Hook-and-compress label propagation: every edge hooks the root with the larger id under the smaller one,
    then pointer jumping flattens the trees; repeat until no edge joins two roots. Runs on NumPy and CuPy and
    needs no graph library (CuPy's `connected_components` needs pylibcugraph).

    Returns:
        (n,) labels; nodes in one component share the smallest node id of that component.
    """
    it = xp.int32 if n < 2**31 else xp.int64      # 32-bit atomics are supported on every GPU
    lab = xp.arange(n, dtype=it)
    if len(i) == 0:
        return lab
    i, j = xp.asarray(i, dtype=it), xp.asarray(j, dtype=it)
    while True:
        li, lj = lab[i], lab[j]
        m = li != lj
        if not bool(m.any()):
            return lab
        i, j, li, lj = i[m], j[m], li[m], lj[m]          # edges inside one tree never matter again
        _scatter_min(xp, lab, xp.maximum(li, lj), xp.minimum(li, lj))
        while True:                                       # pointer jumping to the roots
            nxt = lab[lab]
            if bool((nxt == lab).all()):
                break
            lab = nxt


def connected_components(backend, n, i, j):
    """Component label of each of n nodes: SciPy on the CPU; on the GPU cupyx (if pylibcugraph is installed),
    else `edge_components`."""
    if backend.gpu and not backend.has_cugraph:
        return edge_components(backend.xp, n, i, j)
    w = backend.xp.ones(len(i), dtype=backend.xp.float32)
    g = backend.sparse.coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    return backend.xp.asarray(backend.csgraph.connected_components(g, directed=False)[1])


def hot_cells(xp, X, eps, max_per_cell):
    """Mask of points in grid cells (side `eps`, all columns) holding more than `max_per_cell` points.

    A real object gives at most a few dozen arrows in a window, spread over a handful of such cells, so a cell
    with hundreds or thousands is a pile of false arrows (dense fields). DBSCAN would merge anything inside it
    into one giant cluster that fails the orbit fit, and its neighbour pairs grow as the square of its size."""
    n = X.shape[0]
    if n == 0:
        return xp.zeros(0, dtype=bool)
    cell = xp.floor(X/eps).astype(xp.int64)
    cell = cell - cell.min(axis=0)
    # 64-bit hash of the cell coordinates (wrap-around multiplication); a collision only merges two cells' counts
    mult = (0x9E3779B97F4A7C15 - (1 << 64), 0xC2B2AE3D27D4EB4F - (1 << 64), 0x165667B19E3779F9,
            0x27D4EB2F165667C5, 0x94D049BB133111EB - (1 << 64), 0x2545F4914F6CDD1D)
    key = xp.zeros(n, dtype=xp.int64)
    for d in range(X.shape[1]):
        key = key*xp.int64(31) + cell[:, d]*xp.int64(mult[d % len(mult)])
    order = xp.argsort(key)
    ks = key[order]
    cnt = xp.searchsorted(ks, ks, side='right') - xp.searchsorted(ks, ks, side='left')
    hot = xp.zeros(n, dtype=bool)
    hot[order] = cnt > max_per_cell
    return hot


def dbscan(backend, X, eps, min_samples=3, groups=None, max_pairs=30_000_000):
    """DBSCAN labels (-1 = noise). Core points match sklearn exactly. A border point reachable from several
    clusters joins the one with the smallest label (sklearn: the first one it meets, order dependent), so CPU
    and GPU give the same labels.

    With `groups` ((n,) dense ids 0..G-1), every group is clustered on its own, in one pass; labels are unique
    across groups."""
    xp = backend.xp
    n = X.shape[0]
    labels = -xp.ones(n, dtype=xp.int64)
    if n == 0:
        return labels
    i, j = neighbour_pairs(xp, X, eps, groups=groups, max_pairs=max_pairs)
    deg = bincount(xp, i, minlength=n) + bincount(xp, j, minlength=n) + 1
    core = deg >= min_samples
    if not bool(core.any()):
        return labels
    cc = core[i] & core[j]
    ci, cj = i[cc], j[cc]
    comp = connected_components(backend, n, ci, cj)
    it = xp.int32 if n < 2**31 else xp.int64          # 32-bit atomics are supported on every GPU
    comp = comp.astype(it)
    # border points: the smallest component label among their core neighbours. A plain scatter
    # (labels[bi] = comp[bc]) keeps an arbitrary one on the GPU and the last one in NumPy.
    bi = xp.concatenate([i[core[j] & ~core[i]], j[core[i] & ~core[j]]])
    bc = xp.concatenate([j[core[j] & ~core[i]], i[core[i] & ~core[j]]])
    lab = xp.where(core, comp, n).astype(it)
    if bi.size:
        _scatter_min(xp, lab, bi, comp[bc])
    labels = xp.where(lab < n, lab, -1).astype(xp.int64)
    # relabel to 0..k-1
    used = labels >= 0
    if bool(used.any()):
        u, inv = xp.unique(labels[used], return_inverse=True)
        labels[used] = inv
    return labels
