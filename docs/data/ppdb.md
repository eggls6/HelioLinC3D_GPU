# Rubin PPDB data

The Rubin Prompt Products Database (PPDB) holds every difference-image detection (`DiaSource`) from Rubin
Observatory. Its rows have times and astrometry but no observer position, so they need one conversion step before
linking:

```bash
pip install "heliolinc3d-gpu[ppdb] @ git+https://github.com/eggls6/HelioLinC3D_GPU"   # adds astropy, pyarrow
heliolinc3d-gpu ppdb diasources.csv -o detections.parquet --min-reliability 0.5
heliolinc3d-gpu link detections.parquet -o linkages.parquet --window-nights 14 --workers 8
```

The converter is one file, `heliolinc3d_gpu/ppdb.py`, which also runs on its own with
`python ppdb.py diasources.csv -o detections.parquet`. It reads several files or a glob at once, in chunks of
`--chunksize` rows, and only the columns it needs.

## Many input files: parallel conversion

With many input files, such as one parquet file per night in `dp2_dia/`, `--workers N` converts N files at a time
in separate processes (observer positions, TAI to TDB, cuts):

```bash
heliolinc3d-gpu ppdb dp2_dia/ -o detections.parquet --workers 8 --static-nights 2 --product DP2-DS
```

A parquet dataset directory is split into its data files; CSV files and single parquet files are one unit each, so
one big file still runs on one core. Removing duplicate obsIds, sorting, the static-source filter and `--truth`
labels run once on the merged detections, so the output is the same for any number of workers
(`tests/test_ppdb.py`). Each worker holds its converted files until the merge, so memory is about the same as a
serial run. `heliolinc3d-gpu pipeline` uses 8 workers by default (`--ppdb-workers`). On 8 synthetic files of
400,000 rows, 4 workers took 10 s instead of 25 s on a 4-core machine; the merge, sort and write are not
parallel.

## Parquet and CSV inputs

| Input | Example | Notes |
| --- | --- | --- |
| CSV | `diasources.csv`, `diasources.csv.gz` | 18-digit ids are read as text, so they stay exact. |
| Parquet file | `diasources.parquet`, `.pq`, `.parq`, or no extension (`part-00000`) | Recognised by its `PAR1` magic bytes when the extension is missing. |
| Parquet dataset | `ppdb_export/` | A directory of parquet files, read as one dataset. Hive partitions such as `visit=2026111000041/` or `detector=12/` become columns again. |
| Mixtures | `"exports/*.parquet" old.csv` | Globs, and several inputs of either kind. |

Parquet is read in record batches of `--chunksize` rows with only the needed columns; only the converted rows
(about 25 columns) are kept in memory, not the full PPDB rows. Column names are matched without regard to case, so
exports that lower-case them (`diasourceid`, `midpointmjdtai`, common with TAP and SQL) work too. Empty strings
and `nan` in text columns count as missing either way. The same files give the same detections from CSV and from
parquet; on a 200,000-row PPDB excerpt, positions and times agreed to 10⁻¹¹ days and 10⁻¹³ degrees, and parquet
was about 10 % faster.

Write the output as parquet (`-o detections.parquet`): it keeps integer ids and types, and every other command
reads it. `--truth` takes parquet as well.

## Accepted tables

| Table | Recognised by | `obsId` | Truth column `obj` |
| --- | --- | --- | --- |
| `DiaSource` rows (e.g. `ppdb.DiaSource`) | `diaSourceId`, `midpointMjdTai`, `ra`, `dec` | `diaSourceId` | – |
| Solar System joins (MPC `obsid` + `DiaSource` + `ssObject` columns) | an `obsid` column | `obsid` | `designation` |

Only `midpointMjdTai`, `ra` and `dec` are required. `--id-column` picks another identifier. Long integer ids are
read as text, so 18-digit `diaSourceId`s stay exact. If a CSV stores them in float notation (`7.45e+17`), they have
already lost digits, and the converter refuses to use them as `obsId`.

With an `obj` column, `heliolinc3d-gpu evaluate` scores the linkages against the known objects.

## What the converter computes

| Output column | From | How |
| --- | --- | --- |
| `time` | `midpointMjdTai` | TAI to TDB with astropy (+32.184 s, plus the periodic TDB−TT term). |
| `RA`, `DEC` | `ra`, `dec` | Unchanged (ICRF degrees); RA wrapped into [0, 360). |
| `night` | `midpointMjdTai` | Rubin `dayObs` as an integer MJD, `floor(mjd − 0.5)`: the date in UTC−12h, which changes at Chilean midday. It equals the date in the `visit` id. |
| `x_obs`, `y_obs`, `z_obs` | time and site | Heliocentric ecliptic J2000 position of the Simonyi Survey Telescope (−70.749417° E, −30.244639°, 2663 m) from astropy, including Earth rotation. Computed once per exposure. |
| `sigma_arcsec` | `raErr`, `decErr` | \(\sqrt{(\sigma_\alpha^2+\sigma_\delta^2)/2}\) in arcsec, with `--sigma-floor` (0.05″) added in quadrature for systematics. 0.05″ gives χ²<sub>red</sub> ≈ 1 for pure linkages of 4 or more nights in PPDB data (0.1″ gave 0.16). `raErr` is already an on-sky error. Missing errors get `--sigma-default`. |
| `station` | – | 0. |
| `obsSubID` | `obssubid`, or `diaSourceId` | The source id with its data product, as used in ADES: `LSST-<product>-<id>`, with `--product` (default `AP-DS`, the prompt products). A bare `obssubid` gets the product from the `processing` column, for example `LSST-RFL-DS-…`. |
| `obj` | `designation` | Truth label, with an `obsid` table or `--truth` (below). |

Useful PPDB columns are copied through: `diaSourceId`, `visit`, `detector`, `band`, `psfMag`, `psfMagErr`, `snr`,
`reliability`, `trailLength`, `ssObjectId`, and, for [ADES output](../guide/submission.md), `midpointMjdTai`,
`raErr`, `decErr`, `ra_dec_Cov`. The linker ignores them.

## Truth labels

To count how many known objects are in a data set and how many the linker found
([Findability and scoring](../guide/findability.md)), label the DiaSources with a Solar System table:

```bash
heliolinc3d-gpu ppdb diasources.csv -o det.parquet --truth ssobjects.csv
heliolinc3d-gpu difi det.parquet
```

`--truth` takes tables with `visit`, `ra`, `dec` and `designation` (or `ssObjectId`), such as a join of DiaSources
with ssObject and MPC data. A detection gets the label of the truth row in the same visit within `--truth-radius`
(1″). Matching by position works even where `diaSourceId` was written as a float and lost digits.

The observer positions agree with the PPDB's own Solar System columns (`helio_xyz − topo_xyz`, rotated to the
ecliptic) to 15–60 km, under 0.05″ at the distances in that table. `--ephemeris de440` uses a JPL kernel instead of
astropy's built-in ephemeris.

## Detection cuts

| Cut | Default | Option |
| --- | --- | --- |
| Negative difference-image sources (`isNegative`) | removed | `--keep-negative` |
| Withdrawn sources (`timeWithdrawnMjdTai` set) | removed | – |
| Bad centroids: `centroid_flag`, `glint_trail`, `pixelFlags_saturatedCenter`, `pixelFlags_crCenter`, `pixelFlags_nodataCenter`, `pixelFlags_offimage`, `pixelFlags_bad` | removed | `--keep-flagged` |
| Dipoles (`isDipole`) | kept | `--drop-dipoles` |
| Signal to noise (`snr`) | no cut | `--min-snr` |
| Real/bogus score (`reliability`) | no cut | `--min-reliability` |
| Static sources: seen at the same place on N or more nights | kept | `--static-nights N` (with `--static-match`, `--static-radius`) |

`ssObjectId` and `diaObjectId` of 0 mean "not associated" and become missing values, so unassociated detections
do not share one truth label.

**Static sources.** A moving object does not return to the same position on another night, so a source seen at one
place on two or more nights is a variable star, a transient or an artifact. `--static-nights 2` drops all of them.
`--static-match id` groups detections by `diaObjectId` (Rubin's own association); `position` counts the nights with
a detection within `--static-radius` (1″) and works on any input; `auto` (default) uses `diaObjectId` when present.
The filter runs over all input files together, after the other cuts. Detections associated with a known Solar
System object carry `ssObjectId` and no `diaObjectId`, so `id` matching never drops them. Use it on DP2 and other
large DiaSource tables, where static sources make up much of the data and most of the tracklets.

A cut skips columns that the table does not have, and a missing value passes. Duplicate `obsId`s are dropped. The
converter prints how many rows each cut removed.

The `reliability` cut is the main lever on false detections, and with them on tracklet count and run time. In one
1000-row LSSTCam `DiaSource` sample, 22% of rows were negative and 12% dipoles, and the median reliability of the
rest was about 0.8.

## Python

```python
import pandas as pd
from heliolinc3d_gpu import HelioLinC, hypothesis_grid, ppdb

det = ppdb.convert(pd.read_parquet('diasources.parquet'), min_reliability=0.5)
result = HelioLinC(det).run(hypothesis_grid())
```

`ppdb.convert_files(paths, output, ...)` does the same for files, in chunks, and writes the result.
