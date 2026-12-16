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


def gpu_count():
    """Number of CUDA devices CuPy sees (0 without CuPy or a device)."""
    return _cp.cuda.runtime.getDeviceCount() if _HAS_GPU else 0


def parse_gpus(spec):
    """Device ids from a --gpus value: None or '' (current device only), 'all', or '0,1,3'."""
    if spec is None or str(spec).strip() == '':
        return None
    if str(spec).strip().lower() == 'all':
        return list(range(gpu_count()))
    return [int(x) for x in str(spec).replace(' ', '').split(',') if x != '']


def use_device(dev):
    """Make CUDA device `dev` current for this process (all later CuPy allocations go there)."""
    if dev is not None and _cp is not None:
        _cp.cuda.Device(int(dev)).use()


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

    def device_info(self):
        """(name, free bytes, total bytes) of the current CUDA device through CuPy; None on the CPU."""
        if not self.gpu:
            return None
        dev = _cp.cuda.Device()
        props = _cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props['name']
        name = name.decode() if isinstance(name, bytes) else str(name)
        free, total = _cp.cuda.runtime.memGetInfo()
        return name, int(free), int(total)

    def free_bytes(self):
        """Device memory still available to this process: free memory plus what CuPy's pool holds unused."""
        if not self.gpu:
            return None
        free, _ = _cp.cuda.runtime.memGetInfo()
        pool = _cp.get_default_memory_pool()
        return int(free) + int(pool.free_bytes())

    def __repr__(self):
        if self.gpu:
            try:
                name, _, total = self.device_info()
                return f'Backend(cupy/GPU {_cp.cuda.Device().id}: {name}, {total/2**30:.0f} GB)'
            except Exception:
                pass
        return f'Backend({"cupy/GPU" if self.gpu else "numpy/CPU"})'
