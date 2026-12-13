# Purity and dense cadence

Release 0.2.8 adds steps that cut mixed linkages and keep deep-drilling nights tractable. With the
default settings, a survey-cadence block of Rubin PPDB data gives 93.0 % completeness and 3 mixed linkages in
2,684 (2 in 1,569 after the exclusive step). Release 0.2.7 gave 93.4 % and 12 in 2,577.

!!! warning "Tuned on noiseless data"
    The defaults below were chosen on a 200,000-row excerpt of the Rubin PPDB Solar System table. Every
    detection in it is a known asteroid. There are no artefacts, stationary transients or unassociated
    DiaSources. The measured rates therefore count only linkages that join different asteroids. With real
    alert streams, mixed and false linkages can also form from noise, so check the cuts again on such data.

## What changed

| Step | Where | Default | Effect on the PPDB survey block |
| --- | --- | --- | --- |
| Cluster splitting | `HelioLinC(split_levels=3)`, `--split-levels` | 3 | Completeness at `--cr 0.004` rises from 78 % to 93 %; candidates at the default radius fall from 9,494 to 4,473 and the χ² step is 5× faster. |
| Calibrated errors | `ppdb --sigma-floor` | 0.05″ (was 0.1″) | Pure linkages spanning 4 or more nights have χ²<sub>red</sub> ≈ 1 instead of 0.16. |
| χ² cuts | `--chi2-max`, `--chi2-max-3night` | 10 and 2 (were: none) | Every mixed linkage that passes χ²<sub>red</sub> < 10 spans exactly 3 nights. The stricter cut for 3-night arcs removes most of them. |
| Exclusive linkages | `purify.exclusive`, on unless `--keep-overlaps` | on | No detection appears in two linkages. The best linkage is kept: most detections, then lowest χ²<sub>red</sub>. |
| Deep-drilling thinning | `purify.thin_exposures`, `--thin-gap`, `--thin-repeats` | 30 min, 3 | A deep-drilling block went from 9.5 million tracklets (linking never finished) to 0.6 million (9 minutes). Survey nights keep 99 % of detections. |
| Re-attachment | `purify.reattach`, `--reattach-arcsec` | 1″ | Thinned detections within 1″ of a linkage's orbit, on nights it already covers, are added back and the orbit is refitted. |

The command-line tool applies the χ² cuts, re-attachment and the exclusive step after the fit, in that order.
`HelioLinC.run` in Python returns every candidate, as before. Call the `purify` functions yourself.

## Why a large clustering radius loses objects

A larger radius does not create more false links. It loses objects because DBSCAN chains neighbours. Any arrow
within ε of another joins its cluster, so at a large radius the arrows of nearby objects connect into one cluster.
In the PPDB survey block with 0.2.7 at `--cr 0.008`, clusters held up to 918 objects and 2,730 detections.
Such a cluster fails the orbit fit. Of the 1,195 findable objects that were missed, 1,165 appeared only in
clusters like these. At `--cr 0.0005` the opposite happens: an object's arrows, spread by the grid spacing in
(r, ṙ), no longer reach `min_samples` neighbours, so nothing forms.

Splitting detects the impossible clusters cheaply: a cluster that holds two different detections from one
exposure cannot be a single object. That cluster is clustered again with half the radius, up to
`split_levels` times. Pure clusters are never touched. Cost is negligible at survey density.

| `--cr` [au] | 0.2.7 completeness | 0.2.8 completeness |
| --- | --- | --- |
| 0.002 (default) | 93.4 % | 93.0 % |
| 0.004 | 78.3 % | 92.9 % |
| 0.008 | 27.1 % | 92.6 % |

Completeness of 1,640 findable objects, 20 × 9 hypothesis grid. 0.2.7 at χ²<sub>red</sub> < 10, 0.2.8 with its
default cuts.

## Purity on the PPDB survey block

Nights 60862–60879 (49,079 detections, 9,647 objects, 1,640 findable), 20 × 9 grid, `--cr 0.002`.
"Mixed" linkages hold detections of more than one object. "False" linkages have no object with at least 80 % of
the detections.

| Version and cuts | Linkages | Completeness | Mixed | False | 95 % upper limit on mixed rate |
| --- | --- | --- | --- | --- | --- |
| 0.2.7, χ²<sub>red</sub> < 10 | 2,577 | 93.4 % | 12 | 10 | 7.5 × 10⁻³ |
| 0.2.8 defaults, `--keep-overlaps` | 2,684 | 93.0 % | 3 | 3 | 2.9 × 10⁻³ |
| 0.2.8 defaults | 1,569 | 93.0 % | 2 | 2 | 4.0 × 10⁻³ |

One of the two remaining mixed linkages joins 2025 OT864 with an undesignated Rubin tracklet
(`trksub` RL00bmB). They may be the same object. With about 1,500–2,700 linkages, this sample cannot show a
rate below 10⁻⁴: that needs about 30,000 linkages with none mixed.

On the deep-drilling block (nights 60786–60799, up to 200 detections per object and night), 0.2.8 links 86.6 %
of 187 findable objects with no mixed linkage in 163.

## Static sources and the minimum-motion cut

Stars, galaxies and image-subtraction artefacts that are detected on three nights can link into a linkage that
does not move. The heliocentric fit then places it far away on an unbound orbit. On the Rubin PPDB detections of
November 2026 (0.2.16 GPU run, 692 linkages) 173 linkages moved slower than 0.05″/h, most of them at about
0.002″/h. None of them was a known object, while all 448 identified linkages moved faster.

Could they be distant objects such as TNOs? A bound object still shows parallax from Earth's motion. Along the
lines of sight of these linkages, the slowest any bound object at 30 to 300 au could move was about 0.1 to 0.3″/h
(the minimum over all bound velocities, from Earth's velocity at the epoch of the data). The static linkages move
about 100 times slower than that. Slow real objects do exist, though: an object near its stationary point, or a
very distant comet. The cut is **on by default at 0.05″/h**; turn it off with `--min-motion 0` when you look
for such objects.

`link --min-motion RATE` (default 0.05) drops linkages that are slower than `RATE` (″/h) by more than `--min-motion-nsigma`
(default 3) standard errors, so a slow linkage with a poorly measured rate is kept. The rate is a weighted
straight-line fit in the tangent plane of each linkage. Every result now has the columns `motion_arcsec_h` and
`motion_sigma_arcsec_h`, whether the cut is used or not. `heliolinc3d-gpu motion` applies the same cut to an
existing result:

```bash
heliolinc3d-gpu motion det.parquet links.parquet -o links_moving.parquet          # 0.05"/h by default
heliolinc3d-gpu link det.parquet -o links_all.parquet --min-motion 0              # keep static linkages
```

0.05″/h is about half the slowest rate a bound object at 300 au can have in opposition-like fields. Near the
stationary points of distant objects the true minimum can be lower; check it for your own fields.
