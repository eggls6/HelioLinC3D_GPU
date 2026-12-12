"""A strict CuPy stand-in on the CPU, to test the GPU code path without a GPU.

`ShimArray` wraps a NumPy array the way a `cupy.ndarray` behaves for the purposes of this package:

- implicit conversion to NumPy fails (`np.asarray(a)`, NumPy functions, SciPy, pandas), as in CuPy; use `.get()`,
- arithmetic, indexing and xp functions refuse plain (non-scalar) NumPy arrays mixed with device arrays,
- `xp.repeat` refuses an array of repeat counts (CuPy accepts only an int or a list),
- `xp.bincount` refuses empty input, and `max`/`min`/`argmax`/`argmin`/`median`/`nanmin`/`nanmax` refuse
  empty arrays (CuPy's reductions have no identity),
- non-elementwise functions take device arrays only where CuPy 13 does: e.g. `searchsorted(a, v)` needs both `a`
  and `v` as device arrays (no Python or NumPy scalars), `bincount`, `median`, `unique`, `lexsort`, `cumsum`,
  `broadcast_to`, `where` (condition), `sum`/`max`/`min`, `stack`/`concatenate` elements, `einsum` operands, `linalg.solve`; elementwise ufuncs accept
  Python and NumPy scalars,
- `int()`, `float()`, `bool()` and `len()` work (they synchronise in CuPy).

`shim` is the `xp` module; `cupyx` provides `scatter_min`. `make_backend()` returns a `Backend` that uses them.
"""
import operator
import types

import numpy as np


class ShimArray:
    __slots__ = ('a',)
    __array_priority__ = 1000

    def __init__(self, a):
        self.a = a

    # --- host access: explicit only
    def __array__(self, *args, **kw):
        raise TypeError('Implicit conversion to a NumPy array is not allowed. Please use `.get()` to construct '
                        'a NumPy array explicitly.')

    def get(self):
        return self.a.copy()

    def __int__(self):
        return int(self.a)

    def __float__(self):
        return float(self.a)

    def __bool__(self):
        return bool(self.a)

    def __index__(self):
        return operator.index(self.a)

    def __len__(self):
        return len(self.a)

    def __iter__(self):
        for x in self.a:
            yield _wrap(x)

    def __repr__(self):
        return f'ShimArray({self.a!r})'

    def __format__(self, spec):
        if self.a.ndim == 0:
            return format(self.a.item(), spec)
        raise TypeError('unsupported format string passed to cupy.ndarray.__format__')

    def tolist(self):
        return self.a.tolist()

    def item(self):
        return self.a.item()

    @property
    def shape(self):
        return self.a.shape

    @property
    def size(self):
        return self.a.size

    @property
    def ndim(self):
        return self.a.ndim

    @property
    def dtype(self):
        return self.a.dtype

    @property
    def T(self):
        return ShimArray(self.a.T)

    def __getattr__(self, name):          # methods: astype, sum, max, copy, ravel, reshape, ...
        if name.startswith('__'):         # no __array_interface__ etc.: NumPy must not see the data
            raise AttributeError(name)
        attr = getattr(self.a, name)
        if callable(attr):
            def method(*args, **kw):
                if name in _EMPTY_FAILS and self.a.size == 0:
                    raise ValueError(f'zero-size array to reduction operation {name} which has no identity (CuPy)')
                if name == 'repeat' and _is_array(args[0] if args else kw.get('repeats')):
                    raise ValueError('cupy.ndaray cannot be specified as `repeats` argument.')
                return _wrap(attr(*_unwrap(args), **_unwrap(kw)))
            return method
        return _wrap(attr)

    def __getitem__(self, key):
        return _wrap(self.a[_unwrap(key)])

    def __setitem__(self, key, value):
        self.a[_unwrap(key)] = _unwrap(value)


def _is_array(x):
    return isinstance(x, (ShimArray, np.ndarray))


def _unwrap(x):
    if isinstance(x, ShimArray):
        return x.a
    if isinstance(x, np.ndarray) and x.ndim > 0:
        raise TypeError(f'Unsupported type {type(x)} (a NumPy array mixed with device arrays; use xp.asarray)')
    if isinstance(x, tuple):
        return tuple(_unwrap(v) for v in x)
    if isinstance(x, list):
        return [_unwrap(v) for v in x]
    if isinstance(x, dict):
        return {k: _unwrap(v) for k, v in x.items()}
    return x


def _wrap(x):
    if isinstance(x, np.ndarray):
        return ShimArray(x)
    if isinstance(x, np.generic):        # CuPy reductions return 0-d arrays
        return ShimArray(np.asarray(x))
    if isinstance(x, tuple):
        return tuple(_wrap(v) for v in x)
    if isinstance(x, list):
        return [_wrap(v) for v in x]
    return x


def _binop(name):
    def f(self, other):
        return _wrap(getattr(self.a, name)(_unwrap(other)))
    return f


for _n in ('add', 'sub', 'mul', 'truediv', 'floordiv', 'mod', 'pow', 'matmul', 'and', 'or', 'xor', 'lshift',
           'rshift', 'lt', 'le', 'gt', 'ge', 'eq', 'ne'):
    for _m in (f'__{_n}__', f'__r{_n}__', f'__i{_n}__'):
        if hasattr(np.ndarray, _m):
            setattr(ShimArray, _m, _binop(_m))
for _m in ('__neg__', '__pos__', '__abs__', '__invert__'):
    setattr(ShimArray, _m, (lambda m: lambda self: _wrap(getattr(self.a, m)()))(_m))
ShimArray.__hash__ = None


# number of leading positional arguments that CuPy 13 requires to be cupy.ndarray (None: all of them)
_ARRAY_ARGS = {'searchsorted': 2, 'bincount': 1, 'broadcast_to': 1, 'median': 1, 'nanmin': 1, 'nanmax': 1,
               'cumsum': 1, 'unique': 1, 'lexsort': 1, 'nonzero': 1, 'argsort': 1, 'sort': 1, 'diagonal': 1,
               'cross': 2, 'solve': 2, 'take': 1, 'flatnonzero': 1, 'count_nonzero': 1, 'isin': 2,
               'argmax': 1, 'argmin': 1, 'any': 1, 'all': 1, 'mean': 1, 'std': 1, 'var': 1, 'diff': 1,
               'where': 1, 'sum': 1, 'prod': 1, 'max': 1, 'min': 1, 'amax': 1, 'amin': 1, 'zeros_like': 1,
               'ones_like': 1, 'empty_like': 1, 'full_like': 1, 'transpose': 1, 'reshape': 1, 'ravel': 1}
_SEQ_ARGS = {'stack', 'concatenate', 'vstack', 'hstack', 'column_stack'}
_EMPTY_FAILS = {'bincount', 'max', 'min', 'amax', 'amin', 'argmax', 'argmin', 'median', 'nanmin', 'nanmax',
                'nanargmin', 'nanargmax', 'ptp'}


def _func(f, name):
    def g(*args, **kw):
        if name in ('asarray', 'array', 'ascontiguousarray'):          # explicit host -> device copies
            x = args[0]
            x = x.a if isinstance(x, ShimArray) else x
            return ShimArray(np.array(x, *args[1:], **kw) if name == 'array' else np.asarray(x, *args[1:], **kw))
        if name == 'repeat':
            r = args[1] if len(args) > 1 else kw.get('repeats')
            if _is_array(r):
                raise ValueError('cupy.ndaray cannot be specified as `repeats` argument.')
        if name == 'asnumpy':
            return args[0].get() if isinstance(args[0], ShimArray) else np.asarray(args[0])
        k = _ARRAY_ARGS.get(name)
        if k:
            for x in args[:k]:
                if not isinstance(x, ShimArray):
                    raise NotImplementedError(f'cupy.{name}: only cupy.ndarray is supported here, got {type(x)}')
            if name == 'bincount' and kw.get('weights') is not None and not isinstance(kw['weights'], ShimArray):
                raise NotImplementedError('cupy.bincount: weights must be a cupy.ndarray')
        if name in _SEQ_ARGS and not all(isinstance(x, ShimArray) for x in args[0]):
            raise TypeError(f'cupy.{name}: only cupy.ndarray elements are supported')
        if name == 'einsum' and not all(isinstance(x, ShimArray) for x in args[1:]):
            raise TypeError('cupy.einsum: operands must be cupy.ndarray')
        if name in _EMPTY_FAILS and isinstance(args[0], ShimArray) and args[0].size == 0:
            raise ValueError(f'zero-size array to reduction operation {name} which has no identity (CuPy)')
        return _wrap(f(*_unwrap(args), **_unwrap(kw)))
    return g


class _Module(types.ModuleType):
    def __init__(self, name, base):
        super().__init__(name)
        self._base = base

    def __getattr__(self, name):
        if name == 'asnumpy':
            return _func(None, 'asnumpy')
        attr = getattr(self._base, name)
        if isinstance(attr, types.ModuleType):
            return _Module(f'{self.__name__}.{name}', attr)
        if isinstance(attr, np.ufunc) or (callable(attr) and not isinstance(attr, type)):
            return _func(attr, name)
        return attr                   # dtypes, constants


shim = _Module('cupy', np)


def _scatter_min(a, idx, val):
    np.minimum.at(a.a, _unwrap(idx), _unwrap(val))


cupyx = types.ModuleType('cupyx')
cupyx.scatter_min = _scatter_min


def make_backend(monkeypatch):
    """A Backend on the shim. Patches `cupyx` and the backend module's CuPy handle for the test's duration."""
    import sys

    from heliolinc3d_gpu import backend as bmod
    monkeypatch.setitem(sys.modules, 'cupyx', cupyx)
    monkeypatch.setattr(bmod, '_cp', shim)
    B = bmod.Backend(False)
    B.gpu, B.xp, B.has_cugraph = True, shim, False
    B.sparse = B.csgraph = None
    return B
