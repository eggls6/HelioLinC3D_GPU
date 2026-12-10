# LSST cadence

The validation runs used a 14-day window of the Rubin `baseline_v2.0_1yr` cadence. Scripts are in
[`examples/lsst/`](https://github.com/eggls6/HelioLinC3D_GPU/tree/main/examples/lsst).

## Data

- **Cadence**: Rubin `baseline_v2.0_1yr.db`, from the Sorcha package. Visits are cut to an ecliptic box, and
  detections lie within the 1.75° field radius.
- **Observer**: astropy's built-in ephemeris plus the Rubin site.
- **Populations**: a simple main belt and an NEO population resembling NEOMOD, oversampled 60× so that close
  NEOs are well represented. This is *not* NEOMOD3.
- **Noise**: 250 false detections per square degree per visit, and astrometric noise.
- **Light time**: included in the simulated positions.

The low-elongation box has 202,721 detections on 8 nights over 13 days. 124,631 of them are false.

## Running

```bash
cd examples/lsst
python sim_lt.py window.csv low.csv <dl_min> <dl_max> <beta_min> <beta_max> 1 60 <mba_norm>
python run_lsst.py low.csv low.pkl 8 0.002                 # 8 processes, cr = 0.002
python eval_new.py low.csv low.pkl                          # needs the obj truth column
```

## Results (low elongation)

180 hypotheses, \(c_r = 0.002\). The baseline is the original HelioLinC3D \((r, \dot r)\) scheme, run on the same data.

| Run | MBA | NEO | NEO, ρ < 0.5 au | Clusters | Impure |
| --- | --- | --- | --- | --- | --- |
| Original code | 2529/2610 | 162/238 | 16/52 | 10,565 | 6,782 |
| HelioLinC3D_GPU, no cut | 2529/2610 | 207/238 | 30/52 | 16,873 | 13,023 |
| HelioLinC3D_GPU, χ²<sub>red</sub> < 100 | 2524/2610 | 205/238 | 28/52 | 3,900 | 217 |
| HelioLinC3D_GPU, χ²<sub>red</sub> < 10 | 2506/2610 | 202/238 | 25/52 | 3,620 | 24 |
| HelioLinC3D_GPU, χ²<sub>red</sub> < 3 | 2493/2610 | 202/238 | 25/52 | 3,576 | 4 |

With χ²<sub>red</sub> < 10, HelioLinC3D_GPU finds 25% more NEOs and 56% more close NEOs. It produces 280 times
fewer impure clusters and loses 1% of main-belt objects. The run took 4.2 minutes on 3 CPU processes (version 0.2.0).

!!! note
    The opposition box has not been rerun with HelioLinC3D_GPU yet.
