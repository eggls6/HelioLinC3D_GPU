# Output format

`HelioLinC.run` and `HelioLinC.finalize` return a pandas DataFrame, and `heliolinc3d-gpu link` writes it to disk.
There is **one row per candidate linkage**, sorted by `chi2_red`, best first.

## Columns

| Column | Type | Unit | Description |
| --- | --- | --- | --- |
| `obsIds` | array of `obsId` | – | Detections in the linkage, as the `obsId` values of the input. |
| `n_obs` | int | – | Number of detections, `len(obsIds)`. |
| `n_nights` | int | – | Number of distinct `night` labels among the detections (at least `min_nights`). |
| `r` | float | au | Heliocentric distance of the hypothesis that produced this linkage, at `epoch`. |
| `rdot` | float | au/day | Radial velocity of that hypothesis. |
| `root` | int | ±1 | Sphere intercept used: +1 far root, −1 near root (only possible for `r` below the observer's distance). |
| `var_pos` | float | au² | Spread of the cluster's arrows in position: the Euclidean norm of the three per-axis variances. |
| `var_vel` | float | (au/day)² | The same for velocities. |
| `chi2` | float | – | Sum of squared normalised residuals of the fitted orbit, \(\sum_k (\Delta_{1,k}^2 + \Delta_{2,k}^2)/\sigma_k^2\). |
| `dof` | int | – | Degrees of freedom, \(2\,n_\mathrm{obs} - 6\). |
| `chi2_red` | float | – | `chi2 / max(dof, 1)`. Real objects with correct `sigma_arcsec` give ≈ 1. |
| `x`, `y`, `z` | float | au | Fitted heliocentric ecliptic J2000 position at `epoch`. |
| `vx`, `vy`, `vz` | float | au/day | Fitted heliocentric ecliptic J2000 velocity at `epoch`. |
| `epoch` | float | MJD (TDB) | Reference epoch \(t_\mathrm{ref}\) of the state (by default the middle of the window). |

Residuals \(\Delta_1, \Delta_2\) are measured in the tangent plane of each observed direction, in radians, with
\(\sigma\) from `sigma_arcsec`. The model is two-body heliocentric motion with light time, seen from each
detection's own observer.

## Example

A CSV file written by `heliolinc3d-gpu link`:

```text
obsIds,n_obs,n_nights,r,rdot,root,var_pos,var_vel,chi2,dof,chi2_red,x,y,z,vx,vy,vz,epoch
1690 2102 2517 2937 3355 3770,6,3,3.3766357,0.01,1,4.286418e-08,4.8123873e-08,0.37686823,6,0.062811372,3.0804565,-0.26632522,0.019264677,-0.0001886573,0.0098291557,-3.0270142e-05,61000.012
2486 2906 3325 3740 4155 4559,6,3,3.1023894,0.01,1,4.2858792e-07,4.1864413e-08,0.39192866,6,0.065321443,2.4126147,-0.040361527,0.17874403,-0.00046463909,0.011904826,-0.00095814054,61000.012
```

Runs with [rolling windows](../guide/rolling.md) add `window_start`, `window_end`, `n_windows` and `n_merged`,
and each row's `epoch` is the middle of its own window or joined arc.

## File formats

The command line picks the format from the extension of `-o`:

| Extension | `obsIds` stored as | Notes |
| --- | --- | --- |
| `.csv` | Space-separated string, for example `"12 57 803"` | Human-readable. Ids must not contain spaces. |
| `.parquet` | List of strings | Needs `pyarrow`. Compact for large runs. |
| `.pkl` | NumPy array, original id type | Fastest. Python only. |

`heliolinc3d_gpu.cli.read_result(path, id_dtype=None)` reads any of these back with `obsIds` as NumPy arrays. Pass
`id_dtype` (for example `detections.obsId.dtype`) to recover integer ids from CSV or Parquet.

```python
from heliolinc3d_gpu.cli import read_result
res = read_result('linkages.csv', id_dtype='int64')
members = det.set_index('obsId').loc[res.obsIds[0]]      # detections of the best linkage
```

## What a row means, and what it does not

- **Candidates can overlap.** The same object can appear in several rows, for example with and without one night.
  Different objects can share a false detection. Rows are unique only as detection sets. To get one linkage per
  detection, walk the table in χ² order and skip rows that reuse detections (see the
  [Python API example](../examples/python-api.md#one-linkage-per-detection)).
- **No cut is applied by default.** Mixed clusters are in the table with large χ². Use `--chi2-max`, or filter
  `chi2_red`, before using the result. See [ranking](../guide/ranking.md) for recommended cuts.
- **The state is a two-body fit.** It is a good starting point for full orbit determination (find_orb, OpenOrb,
  or your own fitter, after converting frame and time scale), not a final orbit.
- **`r`, `rdot` and `root` describe the hypothesis**, not the fitted orbit. Compute \(|\mathbf x|\) for the fitted
  distance.

## Run statistics

After a run, `linker.stats` holds:

| Key | Meaning |
| --- | --- |
| `arrows_eval` | Arrows that passed the rate cut, summed over hypotheses and roots |
| `arrows_adm` | Arrows that were also heliocentrically bound |
| `t_hyp`, `t_chi2` | Seconds spent in the hypothesis loop and in the fit |
| `skipped` | Hypothesis roots abandoned at the neighbour-pair limit |

`linker.ntracklets` and `linker.t_tracklets` describe the tracklet step.
