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
