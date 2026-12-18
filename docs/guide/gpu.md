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
| Tracklet building (KD-tree, once per night, parallel over nights) | no, CPU |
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
- **Memory.** Each hypothesis works through the tracklets in batches (`link --batch-pairs`, default `auto`):
  a quarter of the free GPU memory, as CuPy reports it, at about 2 kB per tracklet, so a 40 GB card takes
  batches of roughly 5 million. With more tracklets than one batch, the pairs stay in host memory and go to the
  GPU batch by batch, and the admissible arrows of every batch are moved to host memory as well; the results do
  not depend on the batch size. The `link` output names the GPU and the batch size. The arrows of one hypothesis
  are then clustered in one piece if they fit in half of the free GPU memory (about 400 bytes each), otherwise
  in slabs along their position coordinate of largest spread, each widened by 10 clustering radii so that every
  cluster lies whole in at least one slab; a slab that still runs out of memory is cut in two again. A slab that
  keeps more than three quarters of its parent's arrows (a dense pile narrower than the overlap) is not cut again.
  It is clustered once, and if its neighbour pairs still do not fit, arrows in cells of one clustering radius that
  hold more than 1000 (then 300, then 100) arrows are dropped first. A real object gives a few dozen arrows per
  window, and DBSCAN would merge anything inside such a pile into one cluster that fails the fit. The number dropped
  is printed and shown by `HELIOLINC_PROFILE=1`. Only the detections of a window have to fit on the GPU at once.
  Neighbour search in clustering is done in chunks of 2 million candidate pairs, with up to a quarter of the free
  GPU memory for the neighbour pairs (about 48 bytes each; 100 million pairs on the CPU).

  Check the GPU CuPy sees with
  `python -c "import cupy as cp; d=cp.cuda.Device(); print(d.id, cp.cuda.runtime.getDeviceProperties(d.id)['name'], cp.cuda.runtime.memGetInfo())"`.
- **Speed.** Small arrays make the GPU slow, not fast: every CuPy call costs about 10–30 µs of launch overhead,
  and every `int()`, `bool()`, `nonzero` or boolean mask waits for the device. See below.

## Speed: launches, not arithmetic

The first measurement on real hardware (0.2.14, Rubin PPDB data, 674k detections, 15 rolling windows of 14
nights) took 10,748 s on one GPU and 549 s on 14 CPU processes; per window, the GPU was slower than a single CPU
core. Counting device calls on the CuPy stand-in showed why: cluster splitting looped over the conflicted
clusters in Python (hundreds per hypothesis on deep-drilling data) and ran a full DBSCAN for each, so one
hypothesis made about 270,000 kernel launches and 50,000 host synchronisations, 95 % of them in splitting.

0.2.16 removes the loops (same linkages):

| Per hypothesis, densest window | 0.2.15 | 0.2.16 |
| --- | ---: | ---: |
| kernel launches | 273,000 | 4,300 |
| host synchronisations | 50,000 | 360 |
| χ² fit, launches per window | 999,000 | 291,000 |

- all conflicted clusters of one split level are re-clustered in one grouped DBSCAN pass (`dbscan(...,
  groups=...)`), so splitting costs at most `split_levels` passes per hypothesis,
- the six finite-difference columns of the χ² Jacobian are evaluated in one batched Kepler solve, and the 42
  per-cluster sums use two `bincount` calls instead of 42,
- detection sets and night counts of the clusters are formed with array operations instead of a Python loop.

What remains is a few thousand launches per hypothesis, so a GPU pays off when each launch carries a lot of
work: large windows, many tracklets. On small windows the CPU with `--workers` can still be faster.

### Profiling on your GPU

```bash
python -m cProfile -o gpu.prof -m heliolinc3d_gpu.cli link det.parquet -o /tmp/l.parquet --device gpu \
    --window-nights 14 --step-nights 1
python -c "import pstats; pstats.Stats('gpu.prof').sort_stats('tottime').print_stats(25)"
```

Time spent waiting for the device shows up in the functions that synchronise (`get`, `__bool__`, `__int__`,
`nonzero`); many calls with little time each point to launch overhead. NVIDIA Nsight Systems
(`nsys profile -t cuda,nvtx python -m heliolinc3d_gpu.cli link ...`) shows the kernels themselves.

## Several GPUs

`link --gpus all` (or `--gpus 0,1,3`) runs one process per GPU. The processes memory-map the tracklets and detections from `.npy` files in `TMPDIR` (16 bytes per tracklet), so they share one copy. With `--window-nights`, the windows are spread over
the GPUs; without windows, the hypotheses (per rate band) are. Tracklets are built once (in parallel over nights) and
shared; the final merge and union refit run on the current GPU.

```bash
heliolinc3d-gpu link det.parquet --window-nights 14 --device gpu --gpus all
```

The same by hand from Python: hypotheses are independent, so split the grid, run one process per GPU, and merge
the results:

```python
# worker k of n, with CUDA_VISIBLE_DEVICES=k
L = hg.HelioLinC(df)
cands = [L.link_hypothesis(*h) for h in hg.hypothesis_grid()[k::n]]
pickle.dump(cands, open(f'cands_{k}.pkl', 'wb'))

# afterwards, on one GPU
all_cands = sum((pickle.load(open(f'cands_{k}.pkl', 'rb')) for k in range(n)), [])
result = L.finalize(hg.HelioLinC.merge(all_cands))
```

## Where the time goes with many tracklet batches

When a window has more tracklets than one GPU batch (`GPU batches of at most ... tracklets per hypothesis` in the
log), every hypothesis streams all of the window's tracklets from the memory-mapped store to the GPU, batch by
batch, and the admitted arrows go back to host memory. Since 0.3.6 both sphere roots share one pass over the
batches (before, each root read and sent every batch again), and the host read of the next batch runs in a helper
thread while the GPU works on the current one. Results are unchanged.

To see the split on your data, set `HELIOLINC_PROFILE=1`. Every hypothesis then prints one line on stderr
(the numbers here only illustrate the format):

```text
[profile] r=2.296 rdot=+0 : 412.3s total, 380.1s in 531 tracklet batches (of which 260.4s waiting for host reads), 32.2s clustering; 8123 clusters
```

Much time "waiting for host reads" means the GPU is starved by the disk or page cache (put `TMPDIR` on a fast local
disk, and keep enough free RAM for the window's tracklets to stay in the page cache). Most time in batches but little
waiting means the transfers and the per-batch GPU work dominate.

### Rate index and arrows on the device (0.3.7)

Two more changes for windows with many batches, again with the same results:

- **Rate index.** The first hypothesis of a window sorts the tracklets of every batch by sky rate (chord/Δt) and
  keeps, per block of 4096 sorted tracklets, the smallest rate and the largest observer-baseline rate. A hypothesis
  then streams only the blocks that can pass its speed pre-selection, `chord·ρ_min ≤ v_esc·Δt + baseline`, and the
  device puts them back in stored order, so the arrows and candidates are identical. The index takes 12 bytes per
  tracklet of host memory (about 36 GB for a 3-billion-tracklet DP2 window). `--rate-index auto` (default) uses it on
  a GPU when it fits in a quarter of the free RAM; `on`/`off` force it.
- **Arrows stay on the GPU** between batches while they take less than a quarter of the memory that was free at
  the start of the hypothesis; only beyond that do they move to host memory.

What to expect: in a dense synthetic field (2.7 million tracklets, default grid at ṙ = 0) the rate index streamed
100% of the tracklets for r ≤ 1.7 au, 53% at 2.0 au, 12% at 3.1 au and 6% at 4 au. Most of the time of a hypothesis
grid is spent at small r, where many tracklets become arrows and clustering is expensive, so on that field the total
CPU time hardly changed (87 s to 89 s); the gain is in the streaming part, which matters more on a GPU. The
`[profile]` lines show the streamed fraction of every hypothesis.
