# Validation

## Unit tests

`pytest` runs these on every push (see `.github/workflows/tests.yml`).

| Test | Check | Result |
| --- | --- | --- |
| `test_propagate_vs_spice` | Universal-variable propagation vs SPICE `prop2b`, 2,000 random states including hyperbolic ones, \(\lvert\Delta t\rvert \le 20\) d | max \(\lvert\Delta x\rvert\) = 4e-13 au |
| `test_propagate_round_trip_and_energy` | Forward then backward propagation, and energy conservation | < 1e-10 au, < 1e-12 |
| `test_radial_motion_vs_kepler` | Radial ODE \(r(t)\) with the orbit's \(h\) vs exact two-body motion, \(\lvert\Delta t\rvert \le 8\) d, 8 RK4 steps | < 1e-6 au (typically 1e-7) |
| `test_sundman_is_exact_for_all_conics_and_long_offsets` | Sundman-regularised \(r(t)\), \(\dot r(t)\) vs the universal-variable propagator, 20,000 bound and unbound cases, \(\lvert\Delta t\rvert \le 400\) d | < 1e-9 au, < 1e-11 au/d |
| `test_rk4_auto_steps_scale_with_window` | RK4 with window-scaled steps, windows of 14, 30 and 60 d | < 1e-6 au |
| `test_linker_sundman_and_rk4_give_the_same_linkages` | End to end, synthetic field | identical linkages |
| `test_sphere_intercept_roots` | Near and far roots, misses return NaN | exact |
| `test_dbscan_matches_sklearn` | Grid-hash DBSCAN vs scikit-learn on 22,500 points in 6-D | identical clusters and noise |
| `test_single_station` | End to end, synthetic field | ≥ 90% of objects with χ²<sub>red</sub> < 10 |
| `test_two_stations_link_across` | Earth + L2-like station | ≥ 27/30 objects linked across both stations with χ²<sub>red</sub> < 3 |
| `test_cli_round_trip` | `simulate`, `link`, `evaluate` | runs, columns present |

## Synthetic surveys

| Field | Detections | χ²<sub>red</sub> < 10 | Impure < 10 | Impure, no cut |
| --- | --- | --- | --- | --- |
| [Opposition, 1 station](examples/synthetic.md) | 4,921 | MBA 200/200, NEO 20/20 | 0 | 55 |
| [Opposition, Earth + L2](examples/two-stations.md) | 9,669 | MBA 200/200, NEO 20/20 | 0 | 173 |

## LSST-like data

Low-elongation box, Rubin `baseline_v2.0_1yr` cadence, 202,721 detections (62% false), 14-day window.
See [LSST cadence](examples/lsst.md) for the set-up.

| | MBA | NEO | NEO ρ < 0.5 au | Impure clusters |
| --- | --- | --- | --- | --- |
| Original HelioLinC3D scheme | 2529/2610 | 162/238 | 16/52 | 6,782 |
| HelioLinC3D_GPU, χ²<sub>red</sub> < 10 | 2506/2610 | 202/238 | 25/52 | 24 |

## Known limitations

- The GPU path has not been run on GPU hardware yet.
- The opposition LSST box has not been rerun yet.
- The population model is a stand-in, not NEOMOD3.
- On the LSST data, about 1% of findable main-belt objects have no linkage with χ²<sub>red</sub> < 10.
