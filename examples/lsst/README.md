# LSST-cadence validation scripts

Research scripts behind the [LSST cadence](https://eggls6.github.io/HelioLinC3D_GPU/examples/lsst/) page.

| Script | Purpose |
| --- | --- |
| `sim_lt.py` | Simulate a 14-night ecliptic box with the Rubin `baseline_v2.0_1yr` cadence (light time included). Needs `astropy` and a visit table exported from the cadence database. |
| `run_lsst.py` | Link with multiprocessing: `python run_lsst.py det.csv out.pkl <procs> <cr> [key=value ...]` |
| `eval_new.py` | Recovery and purity against the truth column, for several χ² cuts. |
| `rerefine.py` | Warm-start more χ² iterations on a stored result. |
| `common.py` | Shared helpers (frames, Kepler propagation, reference tracklets). |

For general use, prefer the `heliolinc3d-gpu` command line.
