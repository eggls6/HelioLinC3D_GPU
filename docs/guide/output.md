# Output

`HelioLinC.run` and `finalize` return a pandas DataFrame, and `heliolinc3d-gpu link` writes it to disk. There is
one row per candidate linkage, sorted by `chi2_red` (best first).

| Column | Unit | Meaning |
| --- | --- | --- |
| `obsIds` | – | `obsId`s of the linked detections (array; space-separated in CSV) |
| `n_obs`, `n_nights` | – | Number of detections and distinct nights |
| `r`, `rdot`, `root` | au, au/day, ±1 | Hypothesis and sphere root that produced the linkage |
| `var_pos`, `var_vel` | au², (au/day)² | Spread of the cluster's arrows in position and velocity |
| `chi2`, `dof`, `chi2_red` | – | Fit statistic, \(2n_\mathrm{obs} - 6\), and their ratio |
| `x, y, z` | au | Fitted heliocentric ecliptic J2000 position at `epoch` |
| `vx, vy, vz` | au/day | Fitted velocity at `epoch` |
| `epoch` | MJD TDB | \(t_\mathrm{ref}\) |

The states can seed orbit determination directly, for example in `find_orb` or OpenOrb, after rotating to the
frame those tools expect.

## File formats

| Extension | `obsIds` stored as |
| --- | --- |
| `.csv` | space-separated string |
| `.parquet` | list of strings |
| `.pkl` | NumPy array (fastest, keeps types) |

`heliolinc3d_gpu.cli.read_result(path)` reads any of these back with `obsIds` as arrays.

## Statistics

After a run, `linker.stats` holds `arrows_eval` (arrows after the rate cut), `arrows_adm` (after the admissible cut),
`t_hyp` and `t_chi2` in seconds, and `skipped` (hypotheses abandoned at the pair limit). `linker.ntracklets` and
`linker.t_tracklets` describe the tracklet step.
