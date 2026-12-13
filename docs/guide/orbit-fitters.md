# Orbits and orbit fitters

Each linkage comes with the two-body orbit of the linker's χ² fit: `x`, `y`, `z` [au] and `vx`, `vy`, `vz`
[au/day], heliocentric ecliptic J2000, at `epoch` (MJD TDB), with GM = k² (Gaussian constant). These are starting
orbits from short arcs. To refine them, or to fit with perturbations and catalogue debiasing, hand the linkages
to an orbit fitter:

```bash
heliolinc3d-gpu orbits det.parquet links.parquet -o orbits --trksub-prefix AA
```

This writes `orbits/orbits.csv` (trkSub, state and osculating elements `a`, `e`, `q`, `i`, `node`, `peri`, `M`,
`tp`) and one directory per fitter (`--fitter find_orb grss layup` picks some). Only linkages with
χ²<sub>red</sub> < `--chi2-max` (1.6) are written. With the same prefix, start and `--chi2-max` as
`heliolinc3d-gpu ades --all`, the trkSubs match those of the ADES batch.

| Fitter | Observations | Initial orbit | Run |
| --- | --- | --- | --- |
| [find_orb](https://www.projectpluto.com/find_orb.htm) | `find_orb/obs/<trkSub>.psv`, ADES PSV, one file per linkage | the state, passed with `-v` (heliocentric ecliptic J2000 is `fo`'s default; epoch as JD TDB) | `sh find_orb/run_find_orb.sh [outdir] [trkSub ...]`: one `fo` run per linkage, results and log in `outdir/<trkSub>/` |
| [GRSS](https://github.com/rahil-makadia/grss) | `grss/<trkSub>.xml`, one ADES XML file per linkage (GRSS reads XML; `provID` holds the trkSub) | `grss/initial_orbits.json`: cometary elements `{t, e, q, tp, om, w, i}`, heliocentric ecliptic, radians, MJD TDB | `python grss/fit_grss.py [trkSub ...]` |
| [layup](https://github.com/Smithsonian/layup) | `layup/obs.psv`, ADES PSV | `layup/guess.psv`: layup orbit rows, `FORMAT` CART (heliocentric ecliptic), `epochMJD_TDB`, `flag` 0 | `layup orbitfit obs.psv ADES_psv -pid trkSub -g guess.psv` |

Notes:

- **find_orb** fits each trkSub separately, because `-v` sets the state for every object in a run. Each has its own
  observation file: selecting one object with `-P` from a combined file of 90,000 rows loaded no observations.
- **GRSS** weights by default with the Vereš et al. (2017) scheme, which has no rule for X05 and gives 1.5″ per
  observation. `fit_grss.py` uses the catalogue uncertainties from the ADES file instead (`CATALOG_WEIGHTS = True`),
  deweighted by √(N/5) per night as GRSS does. The starting orbit has no covariance; the script uses a loose
  diagonal one (`SIG`). GRSS downloads SPICE kernels and the MPC observatory list on first use.
- **layup** converts the CART guess to its internal barycentric equatorial format itself.

!!! example "How good are the linker's orbits?"
    On a 4-week Rubin PPDB run (0.2.16 on GPU, 687 linkages with χ²<sub>red</sub> < 1.6, all spanning 3 nights),
    the 427 linkages identified with known asteroids had their semimajor axis within 5 % of the MPC orbit in 90 %
    of cases (within 20 % in 98 %) and their inclination within 1° in 99 %. All 427 were bound. Of the 239
    unidentified linkages, only 28 % had bound orbits.

    Checked by running the exported files: find_orb (built from source) refined three linkages to a = 2.597,
    2.809 and 2.710 au (MPC: 2.603, 2.790, 2.715); GRSS read the XML files and set up its fits (the fits
    themselves need SPICE kernels); layup's own reader read `obs.psv` and `guess.psv`.
