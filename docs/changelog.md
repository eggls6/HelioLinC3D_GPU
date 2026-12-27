# Changelog

## 0.3.17 (2026-12)

- **CI fix, tests only:** `test_pipeline_uses_8_ppdb_workers_by_default` failed on Python 3.10 and 3.11. Its stand-in
  for the converter raised `StopIteration` through a generator, which those versions turn into a `RuntimeError`. It
  now raises its own exception from a plain function. No change to the linker or the pipeline.

## 0.3.16 (2026-12)

- **Fix: clustering could run for hours in dense fields.** When the arrows of a hypothesis exceeded the
  neighbour-pair limit, they were cut into slabs that overlap by 10 clustering radii, and each slab was cut again.
  A dense pile of false arrows (crowded DP2 fields, outer-belt run at r = 4 au) is narrower than that overlap, so
  every slab kept almost all arrows and every level redid the whole job, up to about 4000 times (seen with
  py-spy: 15 levels of `_cluster_tiled` while the GPUs idled). Now a slab that keeps more than three quarters of its
  parent's arrows is not cut again. It is clustered once, and if that still does not fit, arrows in cells of one
  clustering radius holding more than 1000 (then 300, then 100) arrows are dropped first (`cluster.hot_cells`).
  A real object gives a few dozen arrows per window, and DBSCAN would merge anything inside such a pile into one
  cluster that fails the fit. The number dropped is printed, and counted in `stats['hot_arrows']`.
- The neighbour-pair limit of one DBSCAN pass is a quarter of the free GPU memory at about 48 bytes per pair, not a
  fixed 30 million (100 million on the CPU; `HelioLinC.max_pairs` overrides it).
- Same candidates as before wherever clustering fitted (`tests/test_tiles.py`, also with the strict CuPy stand-in).

## 0.3.15 (2026-12)

- **`--drop-known`** for `ppdb` and `link` (`ppdb.known_mask`, `convert_files(drop_known=)`): detections already
  associated with a known Solar System object (`ssObjectId` set and not 0, the DP2 and PPDB convention) are left
  out before linking. `link --drop-known` applies it to an existing detection file, so no reconversion is needed;
  in `pipeline`, pass it in `--link-args` (or `--ppdb-args`). Off by default. Known objects then no longer appear as
  linkages, so recovery of known objects cannot be checked from such a run. The number removed is printed.

## 0.3.14 (2026-12)

- **Fix: `pipeline` crashed when linking found nothing** (`AttributeError: 'DataFrame' object has no attribute
  'obsIds'`, seen on the DP2 inner-Earth-object run). With no linkage, or none below `--chi2-max`, the pipeline now
  skips find_orb and identification and writes empty `report.csv`, `known.csv`, `new.csv`, `rejected.csv` and a
  `summary.json` with zero counts (`tests/test_findorb.py`).

## 0.3.13 (2026-12)

- **`link --rho-min AU`** (`HelioLinC(rho_min=)`, default 0 = off): drops arrows with a detection closer than
  `AU` to the observer. A hypothesis whose \(r(t)\) crosses the observer's distance from the Sun during the window
  puts its sphere through the observer, so detections near opposition land at ranges of a few hundredths of an au.
  There nearly every false tracklet passes the bound-orbit cut and the arrows crowd together, which made such
  hypotheses (about 15 of 306 in the DP2 main grid, r = 0.98 au and neighbours) run far longer than the others.
  With `--rho-min` the speed pre-selection also uses it as the smallest range, so fewer tracklets are streamed.
  The default changes nothing; 0.02 au (about 8 lunar distances) is suggested for large surveys. See
  "Hypotheses through the observer" in the Hypotheses guide.

## 0.3.12 (2026-12)

- **Tracklet building no longer waits on the main process.** Up to 0.3.11 every worker sent its night's pairs back
  through one pipe, and the main process sorted (`np.lexsort`) and wrote them one night at a time. On DP2-size nights
  (hundreds of millions of pairs) that serial step ran at 100% of one core while the other workers sat idle with
  finished nights, and the main process held the waiting results in memory (over 100 GB seen on 126 nights). Now each
  worker sorts its own night (one sort of a combined 64-bit key, about 15 times faster than `np.lexsort`) and writes
  it to a file of its own; the main process only collects the counts and joins the files at the end in 8 threads
  (`os.copy_file_range`, removing each night file after its copy, so disk use stays near one copy). Nights are handed
  out largest first, which shortens the tail when there are only somewhat more nights than workers.
- The tracklet files are byte-for-byte the same as in 0.3.11 for any number of workers (`tests/test_tracklets.py`).

## 0.3.11 (2026-12)

- **Clustering radius that grows with range** (`link --cr-scale down|range|off`, `HelioLinC(rho_scaled_radius=)`):
  `down` (default, as before) uses \(c_r \min(1, \rho)\); `range` uses \(c_r\,\rho\), so that the arrows of
  Centaurs, giant-planet Trojans and TNOs, which spread in proportion to their range, form clusters. With the
  default radius a synthetic outer-Solar-System search found 0–2 of 40 Plutinos, Neptune Trojans and Kuiper-belt
  objects; with `--cr-scale range --vinf-max 10` all 40 of every population, with no impure linkages. New guide
  page "Outer Solar System" with recommended options. `--fixed-radius` still works (same as `--cr-scale off`).

## 0.3.10 (2026-12)

- **Fix: rate index on windows with 2³¹ or more tracklets.** 0.3.7–0.3.9 stopped with "rate index needs fewer than
  2**31 tracklets and detections per window" on DP2-size windows (about 3 billion tracklets per 14-night window).
  The index stores only detection indices and positions inside one batch in 32 bits, so the window's tracklet count
  never mattered; the check is gone, and 64-bit storage is used only if detections or the batch size reach 2³¹.
  Candidates are unchanged (`tests/test_batches.py`).

## 0.3.9 (2026-12)

- **Parallel PPDB conversion** (`ppdb --workers N`, `ppdb.convert_files(workers=)`): input files, and the data files
  of a parquet dataset directory (for example one file per night), are converted in N processes. Duplicate removal,
  sorting, the static-source filter and truth labels still run once on the merged set, so the output is identical to
  a serial run (`tests/test_ppdb.py`, for file lists, dataset directories, hive partitions and CSV). Default 1.
- **`pipeline --ppdb-workers N`**, default 8: the pipeline's conversion step uses 8 processes unless
  `--ppdb-args "--workers N"` says otherwise.

## 0.3.8 (2026-12)

- **Exact radial motion by default** (`link --radial sundman|rk4`, `HelioLinC(radial=)`): the radial Kepler equation
  \(\ddot r = -GM/r^2 + h^2/r^3\) that places detections on the hypothesis sphere is now solved exactly. Sundman
  regularisation (\(dt = r\,ds\)) turns it into a linear oscillator with closed-form \(r(s)\) and \(t(s)\); the time
  equation is solved by Laguerre–Conway iteration (`geometry.radial_state_sundman`). Exact for any window length and
  any orbit type; about the cost of 8 RK4 steps. See "Light time and radial motion".
- **RK4 option with window-scaled steps** (`--radial rk4 --rk4-steps auto|N`, `HelioLinC(rk4_steps=)`): `auto`
  keeps each step at most 0.875 days over the window (8 steps for 14 nights as before, 35 for 60 nights). Up to
  0.3.7 the step count was fixed at 8, which kept r(t) to 1e-6 au only for windows up to about 30 days.
- Same linkages as 0.3.7 on 14-night windows (synthetic tests; `tests/test_radial.py`, and the strict CuPy stand-in in
  `tests/test_gpu_path.py`).

## 0.3.7 (2026-12)

- **Rate index** (`link --rate-index auto|on|off`, `HelioLinC(rate_index=)`): with more tracklets than one batch, the
  tracklets of every batch are sorted by sky rate once per window, and each hypothesis streams only the blocks of 4096
  sorted tracklets that can pass its speed pre-selection. The device restores the stored order, so arrows and
  candidates are identical to 0.3.6 (tests in `tests/test_batches.py` and `tests/test_gpu_path.py`). 12 bytes per
  tracklet of host memory; `auto` uses it on a GPU when it fits in a quarter of the free RAM.
- **Arrows stay on the GPU** between tracklet batches while they take less than a quarter of the free device memory,
  instead of moving to host memory after every batch.
- `[profile]` lines also give the number of tracklets streamed per hypothesis.

## 0.3.6 (2026-12)

- **Fewer transfers with many tracklet batches** (GPU runs whose windows hold more tracklets than one batch, such as
  DP2 with about 3 billion tracklets per 14-night window and ~6 million per batch):
    - Both sphere roots now come from one pass over the batches. Before, `link_hypothesis` streamed every batch
      from the memory-mapped store to the GPU once per root, so each hypothesis read and sent the window's tracklets
      twice. Same arrows in the same order (test in `tests/test_batches.py`).
    - The host read of the next batch (memory-mapped slice, offset, contiguous index arrays) runs in a helper
      thread while the GPU works on the current batch.
    - With a single batch nothing changes (the roots still run one after another, to keep device memory low).
- `HELIOLINC_PROFILE=1` prints one line per hypothesis with the time spent in tracklet batches, waiting for host
  reads, and clustering (`stats['t_batches']`, `stats['t_wait_host']`). See "Running on a GPU".

## 0.3.5 (2026-12)

- **Progress and ETA inside windows on several GPUs or CPU processes.** When whole windows run on a process pool
  (`--gpus 0,1` or `--workers N`), the progress line used to move only when a window finished, which on DP2 means
  hours without an ETA. The worker processes now report every finished hypothesis and fit iteration to the main
  process through a queue, and the `windows` line shows finished windows plus the done fraction of every running
  window, e.g. `3/16 windows done, ...; running nights 60890-60903: hyp 57/180, 60891-60904: hyp 55/180`. It refreshes
  every 5 s and prints per `--progress-interval` in log mode. Results are unchanged. Test in `tests/test_progress.py`.

## 0.3.4 (2026-12)

- **Dedicated searches for unbound objects** (comets, interstellar objects). New option `link --vinf-max KM_S`
  (`HelioLinC(vinf_max=)` in au/day): arrows are admissible when v^2 < 2GM/r + vinf_max^2, and the speed bound
  of the one-time tracklet pre-selection is widened the same way. The default 0 keeps the bound-only cut, so the
  main search is unchanged. New guide page "Unbound objects" with the recommended settings (also a wider ṙ grid and
  `--ratemax-deg`). On a synthetic field with close, fast ISOs (40 to 100 km/s, 0.1 to 1.5 au) the dedicated search
  found 32/32 versus 20/32 for the default search, with MBAs and NEOs unchanged.
- `make_synthetic` / `simulate`: interstellar objects (`n_iso`, `I...`) and near-parabolic comets (`n_comet`,
  `C...`); `evaluate` reports them as classes `ISO` and `comet`. New constant `KM_S`. Tests in
  `tests/test_unbound.py`.

## 0.3.3 (2026-12)

- **Hypotheses of a window split over CPU processes.** With rolling windows, `--workers N` used to give every
  process whole windows, so a run could use at most as many processes as there are windows (for example 3 for
  DP2's 26 nights in 14-night windows with step 7). Now, when there are fewer than about 4 windows (times rate
  bands) per process, the hypotheses of every window are cut into chunks that run on any free process. When all
  chunks of a window are in, its candidates are merged in hypothesis order and fitted in one job on a free process,
  so the linkages are the same as without splitting (new test `tests/test_hyp_split.py`). This adds no filters
  and does not need rate bands. New option `link --hyp-split auto|N` (`rolling(..., hyp_split=)`): `auto` (default)
  splits only when needed, `N` sets the chunks per window, `1` turns splitting off. GPU runs are unchanged.

## 0.3.2 (2026-12)

- New logo and favicon (`docs/assets/logo.svg`, `docs/assets/favicon.svg`) that show massively parallel hypothesis
  testing: many concentric partial shells around the Sun, one per heliocentric distance hypothesis, with the linked
  orbit and its detections on top. The favicon is a simplified version (fewer, thicker shells) that stays legible
  at 16 px. Flat navy and teal style.

## 0.3.1 (2026-12)

- Fixed the CI test failures of 0.3.0:
    - `tests/test_orbits.py::test_export` read the GRSS XML with `pandas.read_xml`, which needs lxml by
      default. lxml is not a dependency; the test now uses the standard-library parser (`parser='etree'`).
    - `tests/test_purify.py::test_reattach_keeps_each_linkage_epoch` compared refitted states to 1e-6 au and
      failed on the GitHub runner by 2.9e-6 au. This was not an epoch error: short arcs (a few nights, 2 to 6
      degrees of freedom) have nearly flat chi^2 valleys, and there the converged state moves by up to ~1e-4 au
      with rounding alone (a 1e-12 relative change of the starting state does it) while chi^2 changes by less
      than 1e-5. The test now compares what the fit determines, the predicted sky positions at the linkage's
      detections with each state at its own epoch (< 1 mas; rounding gives < 0.1 mas, a wrong epoch label gives
      degrees), plus chi^2.
- `pipeline`, `submit`, `find-orb` and the X05 check no longer call `fillna('')` on columns that can be all-NaN
  floats (a `Pandas4Warning` in pandas 3 that will become an error in pandas 4). New helper `ades.text`.

## 0.3.0 (2026-12)

- First 0.3 release: rolls up 0.2.23 to 0.2.29 (parallel tracklets on disk, GPU batches and tiles, several GPUs,
  rate bands, shared memory-mapped workers).
- Fixed the strict docs build (`mkdocs build --strict`): the `rolling` docstring listed `rate_bands`,
  `rate_edges` and `rate_overlap` in one entry, which griffe rejects. They are now documented separately.

## 0.2.29 (2026-12)

- **Parallel rate-band split.** After the tracklet build, sorting the tracklets into rate bands ran on one core
  (about 300 ns per tracklet, so roughly 35 minutes for the 6.5 billion DP2 tracklets). It now runs over chunks of
  10 million tracklets on `--tracklet-workers` processes: a first pass marks the bands of every tracklet and counts
  them, a second pass copies every chunk to its place in the band files. Same band files as before (test in
  `tests/test_tracklets.py`); 2.7x faster on 4 cores, and limited by disk speed on many cores.

## 0.2.28 (2026-12)

- **Tracklets live on disk, not in RAM.** The tracklet build writes the pairs of every night straight to a
  memory-mapped file in a temporary directory (`TMPDIR`), then splits them into rate-band files in chunks of 50
  million. Band edges come from a random sample of 20 million rates. No process, parent or worker, holds the full
  pair list in memory any more: before, the parent kept the 6.5 billion DP2 tracklets (about 100 GB) plus a copy
  per rate band, and each rolling-window worker built a window copy of similar size, so a 44-worker run was killed
  by the out-of-memory killer. Peak RAM is now set by the detections plus the tracklets of one window that a
  worker is linking.
- Detections are sorted by night before linking, so a window is a contiguous slice of rows and of every band file.
- Point `TMPDIR` at a local disk with room for about 16 bytes per tracklet times (2 + band overlap), e.g. about
  300 GB for 6.5 billion tracklets with the default overlap. The directory is removed at the end, also after an
  error (not after `kill -9`; then remove `$TMPDIR/heliolinc_tracklets_*` by hand).
- New `tracklets.TrackletStore`, `tracklets.build_store`; `HelioLinC(tracklets=..., tracklet_offset=...)` accepts
  memory-mapped pairs without copying.
- Results unchanged: identical linkages with and without workers and rate bands on the synthetic tests.

## 0.2.27 (2026-12)

- **No more GPU out-of-memory aborts on dense data.** With several tracklet batches, the admissible arrows of each
  batch are moved to host memory instead of piling up on the GPU (a DP2 window with 3 billion tracklets ran out
  of 47 GB in `propagate`). The arrows of one hypothesis are clustered in one piece when they fit in half of the
  free GPU memory, otherwise in overlapping slabs along their position coordinate of largest spread (overlap 10
  clustering radii); a slab that still runs out of memory is cut in two. On synthetic surveys, slabs of 20 arrows
  find the same objects as one piece, also with simulated out-of-memory errors on the CuPy shim. Slabs are counted
  in `stats['tiles']`.
- `--batch-pairs auto` now uses a quarter of the free GPU memory (was half), leaving room for the arrows.
- `HelioLinC.max_arrows` caps the arrows clustered at once (default: from free GPU memory). Tests in
  `tests/test_tiles.py`.

## 0.2.26 (2026-12)

- **Shared, memory-mapped data for worker processes.** With `--workers N` or `--gpus`, the tracklets of every rate
  band and the linker's detection columns are written once as `.npy` files to a temporary directory (`TMPDIR`)
  and memory-mapped by every worker. Before, each worker received its own pickled copy: with 6.5 billion
  tracklets (about 100 GB) that is 100 GB per process. A rolling-window worker now copies only the detections and
  tracklets of the window it links. The directory is removed at the end. Point `TMPDIR` at a disk with room for
  16 bytes per tracklet plus about 80 bytes per detection.
- New `rolling.share_arrays`, `rolling.load_shared`.

## 0.2.25 (2026-12)

- **Several GPUs:** `link --gpus all` or `--gpus 0,1,3` runs one process per GPU (CuPy device per process).
  Rolling windows are spread over the GPUs; without windows, the hypotheses of every rate band are.
- **Rate bands instead of a lower rate limit:** `--rate-range MIN MAX` (deg/day; default 0.001 3) with
  `--rate-bands N` (equal numbers of tracklets per band) or `--rate-edges`, and `--rate-overlap` (0.5). The
  tracklets are built once over the whole range; each window links the bands one after another and merges their
  candidates before the fit, so memory is set by the largest band. On synthetic surveys three bands give the same
  linkages as one. See [Tracklets](guide/tracklets.md#rate-range-and-rate-bands).
- Without windows, `link` now also builds the tracklets once in the main process (parallel over nights) for the
  GPU path, and reports the rate bands.
- New `tracklets.pair_rates`, `rate_band_edges`, `split_rate_bands`, `rolling.build_tracklets`,
  `backend.parse_gpus`, `use_device`, `gpu_count`; tests in `tests/test_bands_gpus.py`.

## 0.2.24 (2026-12)

- **Tracklet batches on the GPU.** Each hypothesis processes the tracklets in batches (`link --batch-pairs`,
  `HelioLinC(batch_pairs=)`). The default `auto` takes half of the free GPU memory reported by CuPy at about
  2 kB per tracklet (about 10 million per batch on a 40 GB card; 10 million on the CPU). With more tracklets than
  one batch, the pairs stay in host memory and go to the device batch by batch, so device memory no longer grows
  with the number of tracklets of a window. Results are identical for any batch size (tests on the CPU and the
  CuPy shim).
- The backend reports the GPU through CuPy: `link` prints e.g. `Backend(cupy/GPU 0: <device name>, 40 GB)`
  and, for rolling windows, the batch size. New `Backend.device_info()` and `Backend.free_bytes()`.
- Tests in `tests/test_batches.py` and `tests/test_gpu_path.py`.

## 0.2.23 (2026-12)

- **Faster tracklets for large surveys.** Pairs are now searched exposure pair by exposure pair, with the search
  radius set by the largest rate times that pair's time difference, so neighbours in the same exposure are never
  visited. Nights are paired in parallel (`link --tracklet-workers`, all CPUs by default). With `--window-nights`
  the tracklets of every night are built once and reused by all windows; before, every window paired its nights
  again on one core (each night up to 14 times with 14-night windows). On a DP2 run with 2.4 million detections
  per night, 0.2.22 spent hours on one core in the first window before the GPU started. The pairs are identical
  to 0.2.22 (tested against the old radius search). With `--workers` on the CPU, the tracklets are built once
  and shared by the processes instead of once per process.
- **Static-source filter in `ppdb`** (and so in `pipeline --ppdb-args`): `--static-nights N` drops sources seen at
  the same place on N or more nights, by `diaObjectId` or by position (`--static-match`, `--static-radius`). Off by
  default; use `--static-nights 2` on DP2. See [Rubin PPDB data](data/ppdb.md).
- `ppdb`: `ssObjectId` and `diaObjectId` of 0 (not associated, as in DP2) are now missing values. Before, every
  unassociated DP2 detection got the truth label 0. `diaObjectId` is kept in the output.
- New functions `tracklets.night_tracklets`, `tracklets.window_tracklets`, `ppdb.static_sources`; `HelioLinC`
  takes precomputed `tracklets=` and `tracklet_workers=`. Tests in `tests/test_tracklets.py`.

## 0.2.22 (2026-12)

- **New: `heliolinc3d-gpu pipeline`**, from Rubin PPDB tables to known and new objects in one command: PPDB
  conversion, linking, a find_orb fit of every linkage, identification with PPDB Solar System labels and JPL
  sb_ident, and a class per linkage (`known`, `known_bad_fit`, `new`, `uncertain`, `rejected`). Writes
  `report.csv`, `known.csv`, `new.csv`, `rejected.csv`, `new.psv` and `summary.json`; steps are skipped on re-runs
  when their output exists (`--redo STEP`, `--force`). See
  [Pipeline: PPDB to known and new objects](guide/pipeline.md).
- **New: `heliolinc3d-gpu find-orb install`** builds find_orb's `fo` from GitHub into
  `~/.heliolinc3d_gpu/find_orb` (about a minute; git, make, C++17), and **`find-orb fit`** fits linkages with it in
  parallel, each run with its own configuration directory. A fit passes with RMS ≤ 0.3″, at most 10 % outliers
  (residual > 0.5″ and > 3σ) and an orbit that is not significantly unbound (e − 3σ<sub>e</sub> < 1). A fit that fails is retried from find_orb's own initial orbit: starting from
  the linker's state, find_orb sometimes rejected half of a densely observed short arc (tiny catalogue sigmas) and
  converged on the rest.
- New modules `findorb` and `pipeline`; tests in `tests/test_findorb.py` with a stand-in `fo`.

## 0.2.21 (2026-12)

- **Minimum-motion cut** for static sources, on by default: `link --min-motion RATE` (″/h; default 0.05,
  `--min-motion 0` turns it off) with
  `--min-motion-nsigma` (default 3), and a new command `heliolinc3d-gpu motion` that applies it to an existing
  result (same default). Every result gets `motion_arcsec_h` and `motion_sigma_arcsec_h`. On the 0.2.16 PPDB run,
  `--min-motion 0.05` removes 173 of 692 linkages, all unidentified and moving about 0.002″/h, and none of the 448
  known objects. See [Purity and dense cadence](guide/purity.md#static-sources-and-the-minimum-motion-cut).
- New module `motion` (`sky_motion`, `min_motion_cut`) and tests in `tests/test_motion.py`.

## 0.2.20 (2026-12)

- **find_orb export: one observation file per linkage** (`find_orb/obs/<trkSub>.psv`). Selecting one object
  with `fo -P` from the combined file of a full run (90,000 rows) loaded no observations, so most fits failed
  with "very little motion ... probably a star". `run_find_orb.sh [OUT] [trkSub ...]` now runs `fo` on each
  file, keeps its log in `OUT/<trkSub>/fo.log`, prints one line per fit and can run selected trkSubs only.

## 0.2.19 (2026-12)

- **New: `heliolinc3d-gpu orbits`, inputs for the orbit fitters find_orb, GRSS and layup.** For each linkage it
  writes the observations (ADES PSV, or ADES XML per object for GRSS) and the linker's orbit as the starting
  guess: a `fo -v` state per trkSub (`run_find_orb.sh`), GRSS cometary elements (`initial_orbits.json` and
  `fit_grss.py`), and a layup guess file in CART format. `orbits.csv` lists state and osculating elements. See
  [Orbits and orbit fitters](guide/orbit-fitters.md).
- `orbits.elements`: heliocentric ecliptic elements (a, e, q, i, node, peri, M, tp) from linker states, elliptic
  and hyperbolic.
- Tests in `tests/test_orbits.py` (element round trip, hyperbolic orbits, the three exports).

## 0.2.18 (2026-12)

- `sarc`, `ades` and `submit` check only linkages with χ²<sub>red</sub> < 1.6 by default (`--chi2-max`, was 10).
  On the PPDB purity block a cut at 1 left no mixed linkages after de-duplication and a cut at 2 left 1 in 1,564;
  10 was only a loose prefilter. `link` keeps its own defaults (10, and 2 for 3-night arcs).

## 0.2.17 (2026-12)

- **New: `heliolinc3d-gpu submit`, the whole path from linker output to MPC submission files.** It checks the
  SARC / MPC criteria, identifies known objects with JPL's Small-Body Identification API (a few covering exposures,
  cached), asks the Small Body Explorer (sbx.dirac.dev) whether Rubin (X05) has already reported each known
  object and for which dates, and writes unknown linkages that pass as ADES (`new.psv`). Known objects that X05
  has not reported for these dates can go to `known.psv` with their designations (`--known designated`). Every
  linkage gets a `status` in `report.csv`; `summary.json` gives the counts and the next trkSub number. See
  [Submitting to the MPC](guide/submission.md#the-submission-pipeline).
- **ADES batches that Rubin's ssp-vet accepts** (`ades` and `submit`): every X05 row is checked against the
  catalogue by `obsSubID` or by time and position (1 s, 0.1″) before anything is written, and output is split
  into files of at most 10,000 objects and 100 MB (`--max-objects`, `--max-mb`).
- ADES rows can carry `permID` / `provID` for identified objects (`ades.ades_rows(..., designations=...)`).
- New modules `identify`, `x05`, `submit`; tests in `tests/test_submit.py` (offline, with stand-ins for both web
  services).

## 0.2.16 (2026-12)

- **GPU runs were launch-bound: up to 60× fewer kernel launches per hypothesis.** On Rubin PPDB data (674k
  detections, 15 windows of 14 nights) 0.2.14 took 10,748 s on a GPU against 549 s on 14 CPU processes.
  Counting device calls showed about 270,000 kernel launches and 50,000 host synchronisations per hypothesis,
  95 % of them in cluster splitting, which looped in Python over every conflicted cluster (hundreds per
  hypothesis on deep-drilling fields) and ran a full DBSCAN for each. Now:
  - all conflicted clusters of one split level are re-clustered in **one grouped DBSCAN pass**
    (`cluster.dbscan(..., groups=...)`, `neighbour_pairs(..., groups=...)`): pairs never cross groups, and the
    result equals clustering each group alone. About 4,300 launches and 360 synchronisations per hypothesis
    remain;
  - the χ² fit evaluates the six Jacobian columns in **one batched Kepler solve** and forms the per-cluster
    normal equations with two `bincount` calls instead of 42 (3.4× fewer launches; also used by the union
    refit and re-attachment);
  - detection sets and night counts of the clusters are built with array operations instead of a Python loop
    over clusters.
  Candidates are identical to 0.2.15 on the densest PPDB window. The CPU path is about 20 % faster too (4.1 to 3.1 s per hypothesis on that window).
- **Same clusters on CPU and GPU.** A border point (non-core, within reach of two clusters) went to whichever
  cluster was written last: the last one in NumPy, an arbitrary one on the GPU. It now joins the cluster with
  the smallest label on both. This was one source of small CPU/GPU differences; the other is round-off in the
  χ² fits of poorly constrained arcs (see the GPU page).
- GPU page: measured speed, launch counts and how to profile on your own GPU.
- New tests (`tests/test_gpu_speed.py`): grouped DBSCAN against per-group DBSCAN, border points on NumPy and the
  CuPy stand-in, one DBSCAN pass per split level, and the batched Jacobian fit.

## 0.2.15 (2026-12)

- **No more overflow warnings in the χ² fits.** The Kepler solver (`propagate`) started hyperbolic orbits
  from the elliptic guess √μ·|α|·Δt. For the wild trial states that a Levenberg-Marquardt step can propose
  (hyperbolic orbits at hundreds of km/s), that guess is huge, so `cosh`/`sinh` overflowed and the log filled
  with `RuntimeWarning`s from `propagate.py` and `chi2.py`, mostly during the union refit. The trial was
  rejected anyway (non-finite χ²), so results were not affected. Now:
  - hyperbolic rows start from the better of the old guess and Vallado's logarithmic estimate,
  - the hyperbolic Stumpff branch is capped, so it cannot overflow (also where it is evaluated but not used),
  - rows that still do not converge come back as NaN (new `return_ok=True` gives the mask) and are rejected or
    dropped as before, without warnings; the linker drops such arrows explicitly.
  Ordinary orbits are unchanged to 1e-13 au.
- **Fix: re-attachment of thinned detections with rolling windows.** `purify.reattach` refitted every grown
  linkage at the epoch of the first row, but rolling windows and union arcs each have their own epoch. The
  refit then started from a state at the wrong time: the stored state did not match its `epoch` (off by about
  0.01 au on Rubin PPDB data), and a fit that did not recover failed the second χ² cut, so that linkage was
  lost (1 of 1,871 on a 30-night PPDB block with 17 windows). Each linkage now keeps its own epoch.
- New tests: hyperbolic propagation against RK4, absurd states without warnings, LM with a hopeless start, the
  propagator on the CuPy stand-in, and re-attachment with mixed epochs. The test suite passes with
  `-W error::RuntimeWarning`.

## 0.2.14 (2026-12)

- **Progress with ETA** for `link`: a bar on a terminal, or a line every 30 s when stderr goes to a file. It
  follows the hypotheses, the χ² fit (iterations and clusters still improving), rolling windows (including the
  hypotheses and the fit inside the current window) and the union refit. New options `--progress
  {auto,bar,log,off}` and `--progress-interval`; `-v` keeps its extra per-window lines. See
  [Scaling up](guide/scaling.md#following-a-long-run).
- New module `heliolinc3d_gpu.progress` (no extra dependency). `HelioLinC.run`, `HelioLinC.finalize`,
  `rolling` and `union_refit` take `progress=`; `chi2.refine` and `finalize` take a per-iteration `callback`.
- With `--workers N`, hypotheses are now collected as they finish (`imap`), so progress updates during the run.

## 0.2.13 (2026-12)

- **GPU fix**: neighbour search with more than 2 million candidate pairs per stencil offset stopped with
  "Only int or ndarray are supported for v": CuPy 13's `searchsorted` takes no Python or NumPy scalar as the
  value to search. The chunk boundaries are now found with one `searchsorted` on a device array.
- Systematic check of every `xp.*` call in the package against the CuPy 13 API. The CuPy stand-in in the tests
  now enforces it: `searchsorted`, `bincount` (and its weights), `where` (condition), `sum`, `max`, `min`,
  `median`, `nanmin`, `nanmax`, `cumsum`, `unique`, `lexsort`, `argsort`, `diagonal`, `cross`,
  `linalg.solve`, `broadcast_to`, the `*_like` constructors, `einsum` operands and `stack`/`concatenate`
  elements must be device arrays; elementwise functions still accept Python and NumPy scalars. With the old
  code the stand-in reproduces the crash; no other call breaks the rules.
- New tests run the neighbour search and DBSCAN with tiny chunks (1, 7, 50, 97 pairs), so the chunked path is
  exercised on small data.

## 0.2.12 (2026-12)

- **GPU fix**: CuPy's `bincount` fails on an empty array ("zero-size array to reduction operation
  CUPY_CUB_MAX"), where NumPy returns zeros. DBSCAN hit this when a (sub-)cluster had no neighbour pairs, for
  example while splitting clusters. All `bincount` calls now go through `backend.bincount`, which handles empty
  input. The early-exit test in `propagate` no longer takes `max` of an empty array.
- The CuPy stand-in in the tests now also rejects `bincount` on empty input and `max`, `min`, `argmax`,
  `argmin`, `median`, `nanmin`, `nanmax` of empty arrays. New tests cover 0, 1, 2 and 5 isolated points,
  empty clusters, χ² fits and statistics with no members, a hypothesis that yields no arrows, and rolling
  windows that fall into a gap without detections.

## 0.2.11 (2026-12)

- **GPU fix**: neighbour search no longer calls `repeat` with an array of counts, which CuPy rejects
  ("cupy.ndaray cannot be specified as `repeats` argument"). The owner of each candidate pair now comes from
  `searchsorted` on the cumulative counts.
- `geometry.radial_state` no longer uses `xp.shape`.
- **GPU-path tests on the CPU**: `tests/cupy_shim.py` is a strict CuPy stand-in. Like CuPy, it refuses implicit
  conversion to NumPy (NumPy and SciPy functions, `__array__`), NumPy arrays mixed with device arrays in
  arithmetic, indexing and `xp` calls, and array `repeats`. `tests/test_gpu_path.py` runs DBSCAN, the linker,
  rolling windows, re-attachment and `link --device gpu` (single window and rolling) through it and requires the
  same linkages as on the CPU. It reproduced the `repeat` crash before the fix, and found nothing else.

## 0.2.10 (2026-12)

- **GPU fix**: clustering on the GPU no longer needs RAPIDS `pylibcugraph`. `link --device gpu` stopped with
  "pylibcugraph is not available" because CuPy's `connected_components` requires it. Without pylibcugraph,
  connected components now run as array-only hook-and-compress label propagation on the device
  (`cluster.edge_components`); with it, cupyx is used as before. `Backend.has_cugraph` reports which.
- Tests compare the new routine with SciPy on random graphs and long chains, and DBSCAN labels on both paths.

## 0.2.9 (2026-12)

Parquet support across the PPDB tools.

- `ppdb` and `ppdb --truth` read **parquet datasets**: a directory of parquet files (with hive partitions such as
  `detector=12/` turned back into columns), files without an extension (by magic bytes), `.parq`, and any mixture
  with CSV files and globs. Parquet is streamed in batches of `--chunksize` rows with column projection.
- Column names are matched without regard to case, in CSV and parquet (`diasourceid`, `midpointmjdtai`).
- Empty strings and `nan` in `designation` and `obssubid` count as missing, so CSV and parquet inputs give
  identical `obj` and `obsSubID` columns.
- Every command that reads detections or results (`link`, `evaluate`, `difi`, `sarc`, `ades`) accepts parquet
  files and dataset directories.
- `difi -o PREFIX --format parquet` writes `PREFIX_objects.parquet` and `PREFIX_linkages.parquet`.
- `sarc -o report.parquet` stores `submit_obsIds` and `confirm_obsIds` as lists (space-separated in CSV, as
  before). The report is written before the summary is printed.
- ADES: missing `obsSubID` values are written blank.

## 0.2.8 (2026-12)

Purity and deep-drilling changes from linking a 200,000-row Rubin PPDB Solar System excerpt. That data is
noiseless (every detection is a known asteroid), so the new defaults are tuned without artefacts in the input.
Details on the new page User guide → Purity and dense cadence.

- **Cluster splitting**: a cluster holding two detections of one exposure is re-clustered with half the radius,
  up to `--split-levels` (3) times. Completeness at `--cr 0.004` rose from 78 % to 93 % and at 0.008 from 27 % to 93 %; candidates at the
  default radius halved and the χ² step is 5× faster.
- **Exclusive linkages** (module `purify`, on by default in `link`): no detection is reported in two linkages;
  best linkage first. `--keep-overlaps` restores the old output.
- **New default χ² cuts** in `link`: `--chi2-max 10`, and `--chi2-max-3night 2` for arcs spanning exactly 3 nights,
  where all mixed linkages were found. A negative value disables a cut. Previously all candidates were written.
- **Error floor**: `ppdb --sigma-floor` default 0.05″ (was 0.1″), which gives χ²<sub>red</sub> ≈ 1 for pure linkages.
- **Deep-drilling thinning**: `link` links at most `--thin-repeats` (3) exposures of a field per `--thin-gap`
  (30) minutes, then re-attaches thinned detections within `--reattach-arcsec` (1″) of each orbit and refits.
  A deep-drilling block went from 9.5 million tracklets (never finished) to 0.6 million (9 minutes).
- Mixed linkages on the PPDB survey block: 12 in 2,577 (0.2.7, χ²<sub>red</sub> < 10) → 2 in 1,569 at 93.0 %
  completeness.
- `ppdb`'s missing-error default is unchanged (0.1″).

## 0.2.7 (2026-12)

- **Rubin PPDB converter**: `heliolinc3d-gpu ppdb` (module `heliolinc3d_gpu.ppdb`) turns `DiaSource` exports, and
  Solar System joins with MPC `obsid` and `designation`, into linker input. It converts TAI to TDB, adds the Rubin
  observer position in heliocentric ecliptic J2000 from astropy, labels nights by `dayObs`, derives `sigma_arcsec`
  from `raErr`/`decErr` with a systematic floor, and removes negative, withdrawn and badly flagged sources. Optional
  SNR, reliability and dipole cuts. Reads CSV or parquet in chunks; 18-digit ids stay exact.
- **Findability and scoring** in the style of [difi](https://github.com/moeyensj/difi): `heliolinc3d-gpu difi`
  (module `findability`) counts the objects a linker should find (metrics `tracklets`, `singletons`, `sarc`,
  optionally within a window of nights) and scores a result: pure, contaminated and mixed linkages, found objects,
  completeness. `ppdb --truth` labels DiaSources with known objects from Solar System tables.
- **Rubin SARC criteria**: `heliolinc3d-gpu sarc` (module `sarc`) checks each linkage against Rubin's rules for
  community MPC submissions of X05 data (rules A, A3 with single-night confirmations, B for TNOs) and the MPC
  ITF-to-ITF acceptance rules, refitting orbits to the submitted detections with the ADES uncertainties.
- **ADES export**: `heliolinc3d-gpu ades` (module `ades`) writes the passing linkages, one per object, as ADES PSV
  2022 with the X05 header and columns of Rubin's guidance (UTC times from TAI, floors on uncertainties,
  `obsSubID`).
- `ppdb` keeps `midpointMjdTai`, `raErr`, `decErr`, `ra_dec_Cov` and adds `obsSubID` (`--product`).
- New optional dependency group `ppdb` (astropy, pyarrow).
- `evaluate` works with string `obsId`s read by pandas 3.
- Docs: new pages Data formats → Rubin PPDB data, User guide → Findability and scoring, and User guide →
  Submitting to the MPC; the new commands in the command-line reference.

## 0.2.6 (2026-12)

- Docs: new home-page introduction ("Linking asteroid detections from large surveys, on CPU or GPU").
- Docs: "See it in action", an animation of HelioLinC3D_GPU linking a simulated LSST field: nine pointings of
  the LSST focal plane (189 CCDs), six nights, blinking, tracklets, one distance hypothesis moving every tracklet to
  a common time, and the final linkages. It is a dependency-free canvas script
  (`docs/javascripts/linking-animation.js`); its data come from `examples/animation/make_animation_data.py`, which
  simulates, links and writes `docs/assets/linking-animation.json`.

## 0.2.5 (2026-12)

- Docs: University of Illinois Urbana-Champaign colours (Illini Blue and Orange) in light and dark mode.
- Docs: the package version and a "How to cite" link appear in the footer, read from `pyproject.toml` at build time.
- Docs: the home page explains the linking problem in plain terms. The feature cards are reduced to four, and
  "Many stations" is now "Multiple observer support".

## 0.2.4 (2026-12)

- **Rolling linking windows** for long data sets: `heliolinc3d-gpu link --window-nights 14 --step-nights 1`, or
  `hg.rolling(...)` in Python. Windows are linked independently, in parallel over `--workers`.
- Merging across windows with `--merge`: `exact` (identical sets), `subset` (drop contained linkages), and
  `union` (default). `union` joins overlapping linkages into one arc per object and refits a single two-body orbit.
- New output columns for rolling runs: `window_start`, `window_end`, `n_windows`, `n_merged`.
- New guide page: Rolling windows.

## 0.2.3 (2026-12)

- New **References** page, with the HelioLinC3D paper (Cornwall et al. 2026, AJ, submitted), a citation block, and the
  papers the code builds on. Methods pages cite them where they are used.
- New **Data formats** section, with detailed input and output format pages: column types, units, frames, examples,
  file formats and pitfalls. These replace the shorter guide pages.
- The "Reference" tab is renamed **API**.

## 0.2.2 (2026-12)

- Docs: the home-page flowchart now parses in Mermaid 11.

## 0.2.1 (2026-12)

- Renamed to HelioLinC3D_GPU: package `heliolinc3d_gpu`, command and pip name `heliolinc3d-gpu`, repository
  `eggls6/HelioLinC3D_GPU`, docs at https://eggls6.github.io/HelioLinC3D_GPU/.

## 0.2.0 (2026-12)

Faster on CPU and GPU, with identical candidate linkages. The LSST low-elongation box takes 4.2 minutes instead of 20.

- Radial motion integrated once per detection and once per arrow. Light time and the tracklet's second
  detection use Taylor steps. The hypothesis loop is 4× faster.
- The neighbour-search grid uses the three highest-spread phase-space columns, with up to 15× fewer candidate pairs.
- The Kepler solver exits early and computes Stumpff functions with fewer transcendental calls (2.4× faster).
- χ² fit: one propagation per residual evaluation, normal equations reused after rejected steps, and converged
  clusters drop out. 7.8× faster per iteration.
- Default fit iterations raised from 30 to 100. LSST box at χ²<sub>red</sub> < 10: MBA 2431 → 2506, NEO 193 → 202,
  impure clusters 23 → 24.

## 0.1.0 (2026-12)

First release of the standalone (r, ṙ) linker.

- Tracklets built once per window, with a per-hypothesis rate cut.
- Both sphere roots. Lines of sight that miss the sphere are dropped, not passed on as NaN.
- Light-time correction for projection, arrows and the fit.
- Self-consistent \(r(t)\) from the radial Kepler equation, with per-arrow angular momentum.
- Admissible-region cut (heliocentrically bound arrows only).
- Universal-variable propagation for all conics.
- Grid-hash DBSCAN with sparse connected components. Clustering radius scaled with topocentric range.
- Trimmed mean-state statistics and an optional spread limit.
- Scale-free merge across hypotheses (spread relative to the clustering radius).
- Batched Levenberg–Marquardt χ² fit and ranking.
- Per-detection observer positions, station ids, and optional cross-station tracklets.
- NumPy/SciPy and CuPy/cupyx backends.
- `heliolinc3d-gpu` command line (`simulate`, `link`, `evaluate`), synthetic surveys, and documentation.
