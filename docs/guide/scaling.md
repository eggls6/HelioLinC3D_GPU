# Scaling up

## Where the time goes

| Run | Detections | Tracklets | Hypotheses | Link | χ² fit |
| --- | --- | --- | --- | --- | --- |
| [Quickstart](../getting-started/quickstart.md) | 4,921 | 1,330 | 180 | 1 s (3 CPU processes) | 3 s (1 core) |
| [LSST low elongation](../examples/lsst.md) | 202,721 | 1,307,584 | 180 | 121 s (3 CPU processes) | 128 s (1 core, 16,873 candidates) |

The original HelioLinC3D code needed 1.2 minutes for the LSST box, but it does far less: no light time, no
self-consistency, one root, and no fit. It also produced 6,782 impure clusters.

## What makes it fast

These choices help the CPU and the GPU alike, because they remove work instead of moving it:

- **Radial motion once per detection.** The hypothesis' \(r(t)\) is integrated once for every detection. The
  self-consistency iterations integrate it once per arrow, at the first detection. The second detection of a
  tracklet and the light-time offsets follow from a third-order Taylor step, which is exact to 1e-12 au over
  the minutes involved.
- **Adaptive clustering grid.** The grid hash uses the three phase-space columns with the largest spread, not
  the three positions. Near Earth, positions crowd together while velocities stay spread out, so this cuts the
  candidate pairs by up to 15×.
- **Early-exit Kepler solver.** The universal-variable iteration stops when every update is below 1e-13.
  Most states need 4–6 iterations instead of 12.
- **Cheap light time in the fit.** One Kepler propagation per residual evaluation. The light-time offset is a
  second-order Taylor step.
- **Lazy Levenberg–Marquardt.** A cluster rebuilds its Jacobian only after an accepted step. Rejected steps reuse
  it with a larger damping. Clusters leave the batch as soon as they converge.

Together these made the LSST box 4.8× faster (20 to 4.2 minutes). Every candidate linkage is unchanged, and the
fit can afford 100 iterations instead of 30, which recovers more objects (see [validation](../validation.md)).

On a GPU, the χ² fit is the stage that gains most, because it is a few large array operations per iteration.

## On CPU

`--workers N` spreads hypotheses over N processes. Each process reads the detections and builds tracklets itself.
The χ² fit then runs once, in the main process.

```bash
heliolinc3d-gpu link det.parquet -o links.parquet --workers 16 --chi2-max 100
```

With rolling windows (`--window-nights`), whole windows go to the processes. When there are fewer than about four
windows per process (for example 26 nights in 14-night windows with step 7 on 100 cores), the hypotheses of every
window are also cut into chunks that run on any free process (`--hyp-split auto`, the default). When all chunks of a
window are done, its candidates are merged in hypothesis order and fitted in one job, so the linkages are the same
as without splitting. This needs no rate bands or other filters. `--hyp-split N` sets the number of chunks per window,
and `--hyp-split 1` turns splitting off. The cost is that every chunk sends its candidates back to the main process
and the fit job receives them again.

```bash
heliolinc3d-gpu link dp2.parquet -o dp2_links.parquet --window-nights 14 --step-nights 7 --workers 100 --device cpu
```

## Following a long run

`link` shows its progress with an estimated time to finish on stderr, so stdout and the result file are not
affected. On a terminal it is a bar that updates in place:

```text
hypotheses  42%|##########>              | 76/180 [01:12<01:39] r=2.3 au, rdot=+0.005 au/d; 81234 clusters so far
```

When stderr goes to a file (`nohup`, batch jobs, `2> link.log`) it prints one line every 30 seconds instead:

```text
windows: 3.6/40 windows (9%), elapsed 0:21:05, ETA 3:33:10 | window 4/40 nights 60865-60878: hyp 120/180, 412345 tracklets; 5321 linkages so far
```

The stages are:

| Stage | Counts | Notes |
| --- | --- | --- |
| `hypotheses` | hypotheses of one window | with `--workers N`, finished hypotheses from all processes |
| `chi2 fit` | fit iterations | the ETA is an upper bound: clusters leave as they converge, and the fit stops when none is left ("still improving") |
| `windows` | rolling windows | in one process (always on a GPU) it also counts hypotheses and fit iterations inside the current window, so the fraction moves within a window; with `--workers N` or several GPUs it adds the done fraction of every running window, reported by the worker processes after each hypothesis and fit iteration (`running nights ...: hyp k/n`), so the ETA moves long before the first window finishes |
| `union refit` | fit iterations | joining overlapping arcs after the windows |

`--progress bar|log|off` forces a style, and `--progress-interval S` sets the seconds between lines in log mode.
`tail -f link.log` follows a run in the background. In Python, `HelioLinC.run(..., progress='auto')`,
`HelioLinC.finalize(..., progress=...)` and `rolling(..., progress=...)` do the same; the default there is no output.

## Knobs that trade completeness for time

| Knob | Effect |
| --- | --- |
| Fewer hypotheses (`--n-r`, `--n-rdot`) | Linear in run time. Main belt needs far fewer than NEOs. |
| `--roots 1` | Halves the work below 1 au. Loses near-root NEOs. |
| `--sc-iter 1` or `0` | Fewer projections per hypothesis. Mostly affects NEOs. |
| `--var-limit` | Drops loose clusters before the fit. |
| `--chi2-iters` | Maximum fit iterations (default 100). Converged clusters stop early, so the cost is sublinear. Fewer than 60 leaves real links unconverged. |
| `--ratemax-deg` | Fewer tracklets. Loses fast NEOs. |
| `--rho-min` | Speeds up hypotheses whose sphere passes through the observer (see Hypotheses). Loses objects closer than that to Earth. |

## Memory

Each hypothesis is processed independently. Peak memory is set by the largest number of arrows in one hypothesis,
which can be tens of millions for an LSST window. A hypothesis producing more than 30 million neighbour pairs
is skipped and counted in `stats['skipped']`.

Tracklets are kept in memory-mapped files under `TMPDIR` (about 16 bytes per tracklet per copy; the full list
plus one file per rate band). Put `TMPDIR` on a fast local disk with a few hundred GB free for DP2-sized inputs,
and run one pipeline per output directory: two copies at once double the memory and disk use.
