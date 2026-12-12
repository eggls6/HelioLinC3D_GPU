# Running on a GPU

All work inside the hypothesis loop is written against an array module `xp`. On a GPU, that is CuPy, with
connected components computed on the device. Otherwise it is NumPy and SciPy.

CuPy's own `connected_components` needs RAPIDS `pylibcugraph`. If that is installed, it is used; otherwise
HelioLinC3D_GPU uses its own array-only routine (hook-and-compress label propagation with `cupyx.scatter_min`),
which gives the same clusters. `Backend().has_cugraph` tells which one runs. pylibcugraph is optional:
`pip install pylibcugraph-cu12` (Linux, CUDA 12).

```python
import heliolinc3d_gpu as hg
B = hg.Backend()                  # GPU if available
B = hg.Backend(use_gpu=True)      # require a GPU (raises if none)
B = hg.Backend(use_gpu=False)     # force CPU
L = hg.HelioLinC(df, backend=B)
```

```bash
heliolinc3d-gpu link det.csv --device gpu      # or auto (default) / cpu
```

!!! warning "Status"
    The GPU path uses the same code as the CPU path. The test suite runs it on a strict CuPy stand-in
    (`tests/cupy_shim.py`), which rejects implicit device-to-host conversion, NumPy arrays mixed with device
    arrays, array repeat counts, `bincount` or reductions such as `max` on empty arrays, and Python or NumPy
    scalars where CuPy 13 requires a device array (for example the value in `searchsorted`). It checks that the
    linkages equal the CPU ones. It does not reproduce every CuPy restriction; please report problems on real
    hardware in an issue.

## What runs on the device

| Stage | GPU |
| --- | --- |
| Tracklet building (KD-tree, once per window) | no, CPU |
| Rate cut, projection, light time, radial ODE | yes |
| Universal-variable propagation | yes |
| Grid-hash neighbour search, connected components | yes |
| Trimmed means and variances | yes |
| Grouping members into detection sets | no, CPU (small) |
| Batched χ² fit | yes |

Detections and tracklet indices are copied to the device once. Each hypothesis copies back only the members of its
clusters.

## Hardware notes

- **FP64.** Everything runs in double precision. Data-centre GPUs (A100, H100) have full FP64 throughput.
  Consumer GPUs run FP64 at 1/32 to 1/64 of FP32, so expect much smaller gains there.
- **Memory.** Neighbour search is done in chunks of 2 million candidate pairs. One hypothesis of an LSST-sized
  window needs a few GB.
- **Expected speed-up.** About 5–15× over an optimised multicore CPU, based on operation counts. This is an
  estimate and has not been measured.

## Several GPUs

Hypotheses are independent. Split the grid, run one process per GPU, and merge the results:

```python
# worker k of n, with CUDA_VISIBLE_DEVICES=k
L = hg.HelioLinC(df)
cands = [L.link_hypothesis(*h) for h in hg.hypothesis_grid()[k::n]]
pickle.dump(cands, open(f'cands_{k}.pkl', 'wb'))

# afterwards, on one GPU
all_cands = sum((pickle.load(open(f'cands_{k}.pkl', 'rb')) for k in range(n)), [])
result = L.finalize(hg.HelioLinC.merge(all_cands))
```
