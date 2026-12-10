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

## Knobs that trade completeness for time

| Knob | Effect |
| --- | --- |
| Fewer hypotheses (`--n-r`, `--n-rdot`) | Linear in run time. Main belt needs far fewer than NEOs. |
| `--roots 1` | Halves the work below 1 au. Loses near-root NEOs. |
| `--sc-iter 1` or `0` | Fewer projections per hypothesis. Mostly affects NEOs. |
| `--var-limit` | Drops loose clusters before the fit. |
| `--chi2-iters` | Maximum fit iterations (default 100). Converged clusters stop early, so the cost is sublinear. Fewer than 60 leaves real links unconverged. |
| `--ratemax-deg` | Fewer tracklets. Loses fast NEOs. |

## Memory

Each hypothesis is processed independently. Peak memory is set by the largest number of arrows in one hypothesis,
which can be tens of millions for an LSST window. A hypothesis producing more than 30 million neighbour pairs
is skipped and counted in `stats['skipped']`.
