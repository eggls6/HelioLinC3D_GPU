# Pipeline: PPDB to known and new objects

`heliolinc3d-gpu pipeline` takes Rubin PPDB tables to a list of known and candidate new objects in one command.
It runs the steps of the other commands in order and checks every linkage with an independent orbit fit by
[find_orb](https://www.projectpluto.com/find_orb.htm):

```mermaid
flowchart LR
    A[PPDB tables<br>CSV / parquet] -->|ppdb| B[detections.parquet]
    B -->|link| C[linkages.parquet]
    C -->|find_orb| D[orbit fits<br>RMS, outliers, e]
    C -->|identify| E[JPL sb_ident<br>PPDB labels]
    D --> F[known.csv<br>new.csv<br>rejected.csv]
    E --> F
```

```bash
pip install "heliolinc3d-gpu[ppdb] @ git+https://github.com/eggls6/HelioLinC3D_GPU"
heliolinc3d-gpu pipeline "ppdb/diasource_*.parquet" -o run1 --link-args "--window-nights 14 --device gpu"
```

find_orb is built on first use if it is not installed (see [below](#find_orb)). Everything goes into the output
directory:

| File | Contents |
| --- | --- |
| `detections.parquet` | linker input (`heliolinc3d-gpu ppdb`) |
| `linkages.parquet` | linker output (`heliolinc3d-gpu link`) |
| `find_orb/obs/<trkSub>.psv`, `find_orb/out/<trkSub>/` | find_orb's input and output per linkage; `find_orb/find_orb.csv` collects the fits |
| `identification.csv`, `cache/` | PPDB labels and JPL sb_ident matches; cached JPL answers |
| `report.csv` | every fitted linkage: linker values, find_orb fit, identification, `class`, `obsIds` |
| `known.csv`, `new.csv`, `rejected.csv` | short tables per class (below) |
| `new.psv` | ADES PSV of the new candidates, trkSubs as in `find_orb/` |
| `summary.json` | counts per class and per rejection reason, criteria, run times |

## Steps

1. **ppdb**: PPDB DiaSource tables (CSV or parquet, files or dataset directories) are converted as by
   [`heliolinc3d-gpu ppdb`](../data/ppdb.md). Options for that step go in one string, e.g.
   `--ppdb-args "--min-reliability 0.5 --truth ssobjects.parquet"`. Input files are converted by 8 processes
   (`--ppdb-workers`, see [parallel conversion](../data/ppdb.md#many-input-files-parallel-conversion)). With `--detections det.parquet` the pipeline
   starts from an existing linker input instead.
2. **link**: `heliolinc3d-gpu link`, with options in `--link-args` (default `--window-nights 14`, rolling windows
   for multi-week data). The [minimum-motion cut](purity.md#static-sources-and-the-minimum-motion-cut) is on, as in
   `link`.
3. **find_orb**: every linkage with χ²<sub>red</sub> < `--chi2-max` (1.6) is fitted by find_orb, in parallel
   (`--fo-workers`, default: number of CPUs up to 8), starting from the linker's state vector.
4. **identify**: a linkage is *known* when
    - the detections carry PPDB Solar System labels (column `obj`, from `ppdb --truth` or a table that joins
      DiaSources with ssObjects) and one label covers at least `--label-fraction` (90 %) of the linkage, or
    - JPL's [sb_ident](https://ssd-api.jpl.nasa.gov/doc/sb_ident.html) predicts a catalogued object within
      `--radius` (2″) of its detections, as in [`submit`](submission.md). Only linkages without a PPDB label are
      sent to JPL (`--jpl-all` sends all; `--no-identify` none). sb_ident is queried for a few exposures that cover
      all linkages; each query takes one to a few minutes for a Rubin field. Answers are cached in `cache/`.
5. **classify**: each linkage gets a `class`:

| class | identified | find_orb fit | meaning |
| --- | --- | --- | --- |
| `known` | yes | passes | a catalogued object |
| `known_bad_fit` | yes | fails | look at it: usually a linkage with a wrong detection, or a mixed one |
| `new` | no | passes | candidate new object |
| `uncertain` | partly | any | matched a known object in some but not all checked exposures, or several objects |
| `rejected` | no | fails | probably false; `fo_reason` says why |

`new` objects are candidates for follow-up or submission. Before sending them to the MPC, run
[`heliolinc3d-gpu submit`](submission.md) on the same detections and linkages: it applies Rubin's SARC rules
(arc ≥ 3 days, among others), checks for earlier X05 reports and writes ssp-vet compatible batches.

## When a find_orb fit passes

| Criterion | Default | Option |
| --- | --- | --- |
| find_orb produced an orbit | | |
| RMS residual | ≤ 0.3″ | `--max-rms` |
| outliers: observations (used by find_orb or not) with a residual above 0.5″ *and* above 3σ | ≤ 10 % | `--outlier-arcsec`, `--max-outliers` |
| not significantly unbound | e − 3σ<sub>e</sub> < 1 | `--allow-unbound` turns it off |

Outliers are counted from the residuals rather than taken from find_orb's own rejections. find_orb rejects in
units of the ADES uncertainties, which are only 0.01-0.05″ for bright Rubin sources, so on short, densely observed
arcs it sometimes discards half of the observations as blunders and converges on the rest. For the same reason
each fit that fails is tried a second time from find_orb's own initial orbit instead of the linker's state
(`find_orb/out/<trkSub>/restart/`); the fit with fewer outliers, then the lower RMS, is kept (`fo_start` says
which).

The eccentricity test allows for unconstrained fits: on a 2-day arc of a distant object find_orb often ends
with e > 1 and σ<sub>e</sub> of several units (e.g. the known distant object 535021 = 2014 WL509 in the run below:
e = 2.5 ± 11). Such fits pass; `fo_e_sigma` is in `known.csv` and `new.csv`.

`report.csv` has find_orb's elements and fit statistics for every linkage: `fo_a`, `fo_e`, `fo_i`, `fo_q`, `fo_H`,
sigmas, `fo_rms`, `fo_wrms`, `fo_used`/`fo_count`, `fo_n_outliers`, `fo_max_resid`, `fo_arc_days`, `fo_p_neo`
(find_orb's NEO probability), `fo_moid_earth`, `fo_start` and `fo_reason`.

## find_orb

find_orb is Bill Gray's orbit determination software (GPL). The pipeline uses its non-interactive program `fo`,
looked for in this order: `--fo PATH`; `~/.heliolinc3d_gpu/find_orb/bin/fo`; `fo` on the `PATH`. Its data files are
taken from next to the binary (`share/findorb/data`) or from `~/.find_orb`. If none is found, the pipeline builds
it (needs git, make and a C++17 compiler; takes about a minute):

```bash
heliolinc3d-gpu find-orb install                      # into ~/.heliolinc3d_gpu/find_orb
heliolinc3d-gpu find-orb install --prefix /opt/find_orb --update
```

This clones `lunar`, `jpl_eph`, `sat_code` and `find_orb` from [github.com/Bill-Gray](https://github.com/Bill-Gray),
builds the libraries and `fo` (not the curses program `find_orb`), and copies the data files. Each parallel run
gets its own copy of the data directory as its find_orb configuration, so runs do not interfere and `~/.find_orb`
is not touched.

Without a JPL planetary ephemeris find_orb uses its built-in approximations, which is fine for these short arcs.
To use one, download a DE file (e.g. `linux_p1550p2650.440` from
[ssd.jpl.nasa.gov/ftp/eph/planets/Linux](https://ssd.jpl.nasa.gov/ftp/eph/planets/Linux/)) and pass
`--jpl-eph PATH`.

The fits alone, for any linker output:

```bash
heliolinc3d-gpu find-orb fit det.parquet links.parquet -o fo_check
```

## Re-running

Each step is skipped when its output exists, so a re-run with other judgement options takes seconds:

```bash
heliolinc3d-gpu pipeline -o run1 --detections run1/detections.parquet --max-rms 0.2   # only re-judges
heliolinc3d-gpu pipeline "ppdb/*.parquet" -o run1 --redo link --link-args "--window-nights 14 --cr 0.001"
heliolinc3d-gpu pipeline "ppdb/*.parquet" -o run1 --force                             # everything again
```

`--redo STEP` redoes that step and the ones after it. Finished find_orb fits are reused as long as the fitted
linkages and their trkSubs are unchanged (a fingerprint is kept in `find_orb/linkages.sha1`).

## Results on Rubin PPDB data

Two tests on CPU (4 cores), find_orb built by `find-orb install`, no JPL DE file:

| Data | Linkages fitted | known | new | known_bad_fit | uncertain | rejected | find_orb | identification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPDB Solar System excerpt, LSST-cadence block (18 nights, 51,639 detections, all attributed to known objects) | 1533 | 1531 | 0 | 2 | 0 | 0 | 12 s | PPDB labels; JPL for the 2 unlabelled linkages (2 min) |
| PPDB DiaSources, 2026-11-10 to 12-08 (674k detections), 0.2.16 GPU linkages after the 0.05″/h motion cut | 519 | 447 | 71 | 0 | 1 | 0 | 18 s | JPL, 6 fields (13 min) |

- On the labelled block every pure linkage of a known object passes. The two `known_bad_fit` are a linkage with
  two detections off by more than 3σ and a mixed linkage (5 of 7 detections from one object; find_orb: e = 1.47).
  Before the retry from find_orb's own orbit and the σ-aware outlier count, 117 pure linkages failed.
- On the DiaSource run, find_orb RMS is 0.045″ (median) for known and 0.081″ for new objects (all below 0.12″).
  Of the 71 new candidates, 62 are main-belt orbits (2 < a < 3.5 au, median H 18.2), 2 have q < 1.3 au (2-day
  arcs, so the NEO hint is weak), and 2 are unconstrained unbound fits, one of them slow (0.45″/h, H 7.8: a
  distant-object candidate worth follow-up). All are 3-night linkages with 2-day arcs, so none meets the MPC's
  3-day arc rule yet.
- The identification step dominates the run time: JPL's sb_ident takes one to three minutes per Rubin field.
  Its answers are cached, so re-runs take seconds.
