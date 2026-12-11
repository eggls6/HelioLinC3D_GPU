# Findability and scoring

How many objects *should* a linker find? `heliolinc3d-gpu difi` answers that from the detections alone, and then
scores a linking result against it. It follows the definitions of
[difi](https://github.com/moeyensj/difi) ("Did I Find It?", J. Moeyens), reimplemented in NumPy so that no
Rust toolchain is needed.

```bash
heliolinc3d-gpu difi det.parquet                           # findable objects only
heliolinc3d-gpu difi det.parquet links.parquet -o run1     # plus completeness and purity
```

Both need a truth column `obj` in the detections. Synthetic surveys have one. For Rubin data,
`heliolinc3d-gpu ppdb --truth ssobjects.csv` labels DiaSources with the known object they belong to (see
[Rubin PPDB data](../data/ppdb.md)). Detections without a label, or labelled `FD`, are false or unknown: they
are never findable, and in a linkage they count as contamination.

## Findability metrics

| `--metric` | An object is findable if it has … | Defaults |
| --- | --- | --- |
| `tracklets` (default) | tracklets on at least `--min-nights` nights. A tracklet is ≥ `--tracklet-min-obs` detections in one night, consecutive ones ≤ `--max-obs-separation` hours apart, that move ≥ `--min-angular-sep` arcsec. | 3 nights, 2 detections, 1.5 h, 1″ |
| `singletons` | ≥ `--min-obs` detections on ≥ `--min-nights` nights (with ≥ `--min-nightly-obs` per night if exactly `--min-nights` nights). | 6 detections, 3 nights, 1 |
| `sarc` | the detection pattern of Rubin's [SARC submission criteria](submission.md): ≥ 4 nights with ≥ 2 detections over ≥ 3 days, or 3 such nights over 3–15 days plus 2 other nights within 10 days. Rule B for TNOs applies if the detections carry the object's semimajor axis in a column `a_au`. | – |

With `--window-nights N`, the pattern has to fit into N consecutive nights. Use the linking window, for example
14 nights for rolling-window runs. `discovery_night` is the night on which the pattern is first complete.

## Linkage classes

Each linkage is classified by the truth labels of its detections:

| Class | Meaning |
| --- | --- |
| pure | all detections belong to one known object |
| contaminated | the most common object has ≥ (100 − `--contamination`) % of the detections (default 20 %) |
| mixed | anything else |

A pure or contaminated linkage *finds* its object if it holds ≥ `--linkage-min-obs` of its detections (default 6).
Completeness is found findable objects divided by findable objects. Linkages that find objects which are not
findable are listed as `found not findable`.

## Output

The summary has one row per `--chi2-cuts` value:

```text
 chi2_red <  objects  findable  found  completeness %  linkages  pure  contaminated  mixed  found not findable
        inf      220       218    218           100.0      1021   960             4     57                   0
       10.0      220       218    217            99.5       952   952             0      0                   0
```

With `-o PREFIX`, `PREFIX_objects.csv` has one row per object (`findable`, `discovery_night`, `found_pure`,
`found_contaminated`, `found`), and `PREFIX_linkages.csv` is the linking result with the class columns added.

In Python: `findability.findable_objects`, `findability.classify_linkages`, `findability.summarize`.
