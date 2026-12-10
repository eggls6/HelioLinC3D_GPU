# Python API

## The basic loop

```python
import pandas as pd
import heliolinc3d_gpu as hg

df = pd.read_parquet('detections.parquet')       # see "Input data"
L = hg.HelioLinC(df, cr=0.002, min_nights=3,     # tracklets are built here
                 light_time=True, sc_iter=2, roots=(1, -1))
res = L.run(hg.hypothesis_grid(0.8, 4.0, 20, 0.02, 9), verbose=True)
good = res[res.chi2_red < 10]
```

`run` is equivalent to:

```python
cands = [L.link_hypothesis(r, rdot) for r, rdot in hypotheses]   # per hypothesis
merged = hg.HelioLinC.merge(cands)                                 # one copy per detection set
res = L.finalize(merged, chi2_iters=100)                           # batched fit, sorted by chi2_red
```

These steps can be split across processes, machines or GPUs, because candidates are plain Python tuples.

## Parallel on CPU

```python
from multiprocessing import get_context
import pandas as pd
import heliolinc3d_gpu as hg

_L = None
def _init(path):
    global _L
    _L = hg.HelioLinC(pd.read_csv(path), backend=hg.Backend(use_gpu=False))
def _work(h):
    return _L.link_hypothesis(*h)

if __name__ == '__main__':
    with get_context('spawn').Pool(8, initializer=_init, initargs=('det.csv',)) as pool:
        cands = pool.map(_work, hg.hypothesis_grid())
    L = hg.HelioLinC(pd.read_csv('det.csv'))
    res = L.finalize(hg.HelioLinC.merge(cands))
```

## One linkage per detection

The output can contain overlapping linkages. This greedy pass keeps the best-ranked linkage and drops anything
that reuses its detections:

```python
def unique_linkages(result, chi2_max=10):
    used, keep = set(), []
    for k, ids in enumerate(result.obsIds):
        if result.chi2_red.iat[k] >= chi2_max:
            break                                  # result is sorted by chi2_red
        if used.isdisjoint(ids):
            keep.append(k); used.update(ids)
    return result.iloc[keep].reset_index(drop=True)
```

On the quickstart field (seed 7), this turns 1,049 candidates into 244 linkages covering all 220 objects, with no
impure ones. Some objects keep two disjoint linkages, for example different groups of nights.

## Lower-level pieces

Every stage is a function on arrays and can be used on its own. See the [API reference](../reference/api/linker.md):
`tracklets.make_tracklets`, `geometry.project`, `propagate.propagate`, `cluster.dbscan`,
`stats.trimmed_mean_var` and `chi2.refine`.
