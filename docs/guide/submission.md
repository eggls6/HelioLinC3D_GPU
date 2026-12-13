# Submitting Rubin linkages to the MPC

Community submissions of Rubin (X05) data go through Rubin's implementation of the MPC's Singletons and Archival
Observations Committee (SARC) process: Rubin vets each linkage before it is reported to the MPC. Two commands help
prepare such a submission, following Rubin's guidance (M. Jurić, draft of 24 November 2026). They only check and write files; sending the file, the SARC review and the MPC's
decision are separate steps.

```bash
heliolinc3d-gpu sarc det.parquet links.parquet -o sarc.csv                     # per-linkage report
heliolinc3d-gpu ades det.parquet links.parquet -o batch1.psv \
    --submitter "A. Astronomer" --institution "Example University" \
    --trksub-prefix AA --funding "..." --comment "Rubin DP2 DiaSources"
```

`det.parquet` must come from `heliolinc3d-gpu ppdb`, which keeps the catalog columns that ADES needs.

## Criteria checked

Linkages must pass the MPC's [ITF-to-ITF rules](https://docs.minorplanetcenter.net/mpc-ops-docs/identifications/acceptance-criteria/)
and one of Rubin's two rules:

| Rule | Requirement |
| --- | --- |
| **A** | Every submitted night has ≥ 2 detections; χ²/dof ≤ 2 for the orbit fitted to them. |
| **A3** | Rule A with exactly 3 such nights, plus ≥ 2 single-detection nights within 10 days, each within 0.6″ of the position predicted by the orbit fitted to the 3 nights alone. The single nights confirm the linkage; they are listed in `confirm_obsIds` and are not submitted. |
| **B** (TNOs) | Fitted a ≥ 30 au; ≥ 8 detections on ≥ 6 nights within 30 days; ≥ 1 night with ≥ 2 detections; χ²/dof ≤ 2. Single-detection nights are submitted. |
| MPC, before fitting | ≥ 3 nights; arc ≥ 3 days; ≤ 15 days for 3 nights; the arc does not both start and end with a single-detection night. |
| MPC, after fitting | RMS ≤ 0.25″ for 3 nights with arc < 15 days, or more nights with arc < 10 days. (The MPC accepts more for well-determined orbits; orbit quality is not estimated here, so this check is stricter.) |
| Known objects | With `--known-column obj`, linkages containing detections that are already attributed to an object fail. |

For rule A, detections on single-detection nights are dropped from the submitted set and the orbit is refitted
to the rest. The χ² uses the uncertainties that will be submitted: catalog errors with a 0.01″ floor
(`--sigma catalog`, default). These are much smaller than the linker's `sigma_arcsec`, so χ²/dof ≤ 2 is a strict
test. `--sigma linker` uses `sigma_arcsec` instead. Multi-apparition rules are not checked.

Only linkages with the linker's χ²<sub>red</sub> below `--chi2-max` (default 1.6) are checked. On the PPDB purity
block, χ²<sub>red</sub> < 1 left no mixed linkages after de-duplication (0 of 1,537, 90.8 % completeness) and < 2
left 1 of 1,564; 1.6 lies between. This cut uses the linker's `sigma_arcsec`, the SARC χ²/dof ≤ 2 uses the catalog
errors, so both apply.

Linkages that pass and share detections are usually fragments of the same object. `sarc_unique` keeps one of them,
the one with most submitted detections, then lowest χ²/dof; `ades` writes only those.

## The report

`sarc.csv` is the linking result with `sarc_ok`, `sarc_unique`, `sarc_rule`, `sarc_reason` (why it fails),
`sarc_chi2_dof`, `sarc_rms_arcsec`, `sarc_a_au` (osculating semimajor axis), `sarc_arc_days`,
`n_tracklet_nights`, `submit_obsIds` and `confirm_obsIds`.

## ADES output

ADES PSV, version 2022, with the header and columns of Rubin's guidance:

| Column | Value |
| --- | --- |
| `trkSub` | `--trksub-prefix` + base-36 counter, 8 characters. Never reuse one for another object: continue numbering with `--trksub-start` or change the prefix for each batch. |
| `mode`, `stn` | CCD, X05 |
| `obsTime` | `midpointMjdTai` converted to UTC with astropy, to the millisecond, with a trailing Z |
| `ra`, `dec` | as in the catalog |
| `rmsRA`, `rmsDec` | `raErr`, `decErr` × 3600 with a 0.01″ floor in quadrature |
| `rmsCorr` | `ra_dec_Cov / (raErr · decErr)`, blank if not available |
| `astCat`, `photCat` | Gaia3, LSST2502 |
| `mag`, `rmsMag`, `band` | `psfMag`, `psfMagErr` with a 0.01 mag floor, band as Lu … Ly |
| `obsSubID` | LSST-&lt;product&gt;-&lt;source id&gt;, from `ppdb` (`--product`, or the `obssubid` column) |

Values that were not measured stay blank. `--all` writes every linkage, checked or not, for inspection.

## Batches that Rubin's ssp-vet accepts

Rubin vets community batches of X05 data with `ssp-vet`: every X05 row must match a catalogue detection, by
`obsSubID` or by time and position (within 1 s and 0.1″), or the whole batch is refused; rows of other stations
are ignored; a batch holds at most 10,000 objects and 100 MB. `ades` and `submit` therefore

- check every X05 row against the detection table before writing (`ades.verify_rows`). If one does not match,
  nothing is written and the failing rows are listed with their time and position offsets. `--no-vet` skips the
  check (for `ades` only);
- split the output into batches of whole objects, at most `--max-objects` (10,000) objects and `--max-mb` (100)
  MB each: `batch1.psv` if one is enough, otherwise `batch1_001.psv`, `batch1_002.psv`, ...

Rows are written straight from the catalogue (positions to 1e-7°, times to the millisecond), so offsets are
below 0.001″ and 1 ms. On a 4-week PPDB run all 83,392 detections of 634 linkages matched by `obsSubID`, and
also by time and position alone.

## The submission pipeline

`heliolinc3d-gpu submit` runs every step from linker output to submission files, and records why each linkage is
or is not submitted:

```bash
heliolinc3d-gpu submit det.parquet links.parquet -o batch1 \
    --submitter "A. Astronomer" --institution "Example University" --trksub-prefix AA
```

```mermaid
flowchart LR
  L[linkages] --> S[SARC / MPC<br>criteria]
  S --> K[known objects?<br>JPL sb_ident]
  K -->|unknown| N[new.psv<br>trkSub]
  K -->|known| X[reported by X05?<br>Small Body Explorer]
  X -->|not for these dates| D[known.psv<br>permID / provID<br>optional]
  X -->|same dates| Z[not submitted]
```

1. **SARC check**, as `sarc` above.
2. **Known objects.** The [JPL Small-Body Identification API](https://ssd-api.jpl.nasa.gov/doc/sb_ident.html)
   predicts the positions of all known asteroids in a field for a station and time. The pipeline picks a few
   exposures that together contain detections of every linkage (a greedy set cover; 6 exposures covered 634
   linkages of a 4-week PPDB run) and asks for one field per exposure, spanning its detections, with precise
   ("two-pass") positions. A linkage is identified with an object when one of its detections lies within
   `--radius` (2″) of the same object in every queried exposure; `--per-link 2` checks two exposures per
   linkage. Answers are cached in `OUTPUT/cache`, so a re-run needs no network.
3. **Already reported by X05.** For identified objects the [Small Body Explorer](https://sbx.dirac.dev/station/X05),
   which mirrors the MPC's submission records, tells which X05 submissions contain the object, the first and last
   observation in each, and who discovered it. `--x05-since 2026-08-01` counts only submissions sent from then on.
   The Explorer lists objects per submission, not single observations, so "same dates" means that an X05
   submission containing the object spans the linkage's time range.
4. **ADES**: unknown linkages that pass go to `new.psv` with trkSubs. Known objects are left out by default
   (Rubin reports X05 detections of known objects itself); `--known designated` writes those that X05 has not
   reported for these dates to `known.psv`, with `permID` (numbered) or `provID` instead of a trkSub.

Output, in the directory given by `-o`:

| File | Content |
| --- | --- |
| `report.csv` | every linkage with the SARC columns, `known`, `known_name`, `known_number`, `known_designation`, `known_sep_arcsec`, `known_V`, `known_checked`, `known_matched`, `known_conflict`, `x05_reported`, `x05_same_dates`, `x05_submissions`, `discovery_stn`, `trkSub` and `status` |
| `summary.json` | counts per status, files written, and `next_trksub_start` for the next batch |
| `new.psv`, `known.psv` | ADES batches (only with `--submitter` and `--institution`) |
| `identify_exposures.csv` | the exposures queried at JPL and the number of known objects in each field |
| `x05_submissions.csv` | X05's submissions with their first and last observation times |

| `status` | Meaning |
| --- | --- |
| `new` | passes SARC, no known object matches: submitted in `new.psv` |
| `known_not_reported` | known object that X05 has not reported |
| `known_reported_other_dates` | known, reported by X05 in submissions that do not span these dates |
| `known_reported_same_dates` | known, an X05 submission with this object spans these dates: never submitted |
| `known_unchecked` | known, X05 check switched off (`--no-x05`) |
| `uncertain_identification` | matched a known object in some but not all queried exposures, or several objects: held back |
| `duplicate` | passes SARC but shares detections with a better linkage |
| `fails_sarc` | fails the SARC or MPC criteria (`sarc_reason`) |

The JPL and Explorer steps need network access to `ssd-api.jpl.nasa.gov` and `sbx.dirac.dev`; `--no-identify`
and `--no-x05` switch them off. The Explorer is an unofficial service whose interface can change; the module
`x05` documents the calls it makes. Without `--submitter` and `--institution` only the report is written.

!!! example "A 4-week Rubin PPDB run (10 Nov to 8 Dec 2026)"
    Of 634 linkages, 427 were identified with known asteroids (424 within 1″, no object twice), and 67 of
    those had been reported by X05, but in submissions of observations made before 15 July 2026, so none for
    these dates. 207 linkages matched no known object. None passed the MPC criteria, because every linkage
    spans three consecutive nights, an arc of about 2 days, and the MPC asks for at least 3 days. Linking with
    a longer `--min-nights` or wider windows is needed before such a batch can be submitted.
