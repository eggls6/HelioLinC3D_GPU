"""Array backend: CuPy on a GPU when available, otherwise NumPy. All hot code is written against `xp`."""
import numpy as np

try:
    import cupy as _cp
    _HAS_GPU = _cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # no cupy, no driver or no device
    _cp, _HAS_GPU = None, False


def bincount(xp, x, weights=None, minlength=0):
    """`xp.bincount` that also accepts an empty `x` (CuPy's bincount fails on empty input; NumPy returns zeros)."""
    if x.size == 0:
        return xp.zeros(minlength, dtype=xp.float64 if weights is not None else xp.int64)
    return xp.bincount(x, weights=weights, minlength=minlength)


class Backend:
    """Array backend used by all per-hypothesis code.

    Args:
        use_gpu: True forces CuPy (raises if no CUDA device), False forces NumPy, None picks the GPU
            when one is available.

    Attributes:
        xp: `cupy` or `numpy`.
        sparse, csgraph: matching sparse-matrix and graph modules (cupyx or scipy).
        gpu: whether the GPU is used.
        has_cugraph: whether cupyx graph routines work (they need pylibcugraph). Without it, clustering uses
            an array-only connected-components routine on the GPU.
    """

    def __init__(self, use_gpu=None):
        if use_gpu is None:
            use_gpu = _HAS_GPU
        if use_gpu and not _HAS_GPU:
            raise RuntimeError('use_gpu=True but no CuPy/CUDA device is available')
        self.gpu = bool(use_gpu)
        if self.gpu:
            import cupyx.scipy.sparse as sparse
            import cupyx.scipy.sparse.csgraph as csgraph
            self.xp, self.sparse, self.csgraph = _cp, sparse, csgraph
            try:
                import pylibcugraph  # noqa: F401
                self.has_cugraph = True
            except Exception:  # not installed, or broken against this CUDA
                self.has_cugraph = False
        else:
            import scipy.sparse as sparse
            import scipy.sparse.csgraph as csgraph
            self.xp, self.sparse, self.csgraph = np, sparse, csgraph
            self.has_cugraph = False

    def asarray(self, a, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def host(self, a):
        """Copy an array to host memory as a NumPy array."""
        return _cp.asnumpy(a) if self.gpu else np.asarray(a)

    def __repr__(self):
        return f'Backend({"cupy/GPU" if self.gpu else "numpy/CPU"})'
