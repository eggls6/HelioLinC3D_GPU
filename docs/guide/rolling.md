# Rolling windows

A long data set, such as a survey season, is linked in **rolling windows**. Each window spans `window_nights`
consecutive nights and starts `step_nights` after the previous one. Every window is linked on its own, with its own
tracklets and its own reference epoch (the middle of the window). The linkages of all windows are then merged.

```bash
heliolinc3d-gpu link season.parquet -o season_links.parquet \
    --window-nights 14 --step-nights 1 --workers 16 --chi2-max 100
```

```python
import heliolinc3d_gpu as hg
res = hg.rolling(detections, window_nights=14, step_nights=1, workers=16, chi2_max=100)
```

All other linking options (hypotheses, `cr`, light time, stations, and so on) apply to every window.

## Windows

Windows are defined on the `night` labels, so the labels should count **calendar nights**, for example
`floor(mjd + lon_east_deg/360 - 0.5)` (see the [input format](../data/input.md#nights)). A window starting at label
\(s\) holds the nights \(s \le \text{night} \le s + N - 1\), whether or not every one of them was observed. Starts run
from the first label in steps of `step_nights`, and a last window is added so that it ends on the final night.
Windows with fewer than `min_nights` observed nights are skipped.

`hg.window_starts(detections.night, 14, 1)` lists the windows without linking anything.

## Merging overlapping windows

With a step shorter than the window, the same object is found in several windows. `--merge` controls how the
results are combined:

| Mode | What it does |
| --- | --- |
| `none` | Keeps every linkage of every window. |
| `exact` | Keeps one row per identical detection set (the lowest χ²<sub>red</sub>). `n_windows` counts how many windows found it. |
| `subset` | `exact`, then drops a linkage whose detections are all contained in a larger linkage, when both have χ²<sub>red</sub> < `--merge-chi2` (default 10). |
| `union` (default) | `subset`, then joins linkages that share detections into one arc, and fits a single two-body orbit to all its detections. The joined arc replaces its members if its χ²<sub>red</sub> < `--merge-chi2`. Otherwise the members are kept. |

Only linkages with χ²<sub>red</sub> < `--merge-chi2` take part in subset removal and joining. Worse rows are passed
through unchanged, unless `--chi2-max` removed them already.

`union` gives about one linkage per object, covering every night in which it was linked. The fit starts from the
best member's orbit, propagated to the middle of the joined arc, which becomes its `epoch`. Joined arcs have
`n_merged` > 1, and NaN `var_pos` and `var_vel` because they are no single cluster.

!!! note "Two-body arcs"
    Joined arcs are fitted with two-body heliocentric motion. Over a few weeks this is accurate for main-belt
    objects. For NEOs passing close to Earth, planetary perturbations can push χ² above the threshold. The arc is
    then not joined, and the per-window linkages are kept instead.

## Example

A 30-day synthetic survey with 18 observed nights, 150 main-belt objects, 15 NEOs and 100 false detections per visit,
linked in 14-night windows stepped by 2 nights (9 windows, 3 CPU processes, 17 s):

| Merge | Rows | χ²<sub>red</sub> < 10 | Impure at < 10 | Objects found |
| --- | --- | --- | --- | --- |
| `none` | 10,971 | 10,324 | 0 | 149/149 MBA, 15/15 NEO |
| `exact` | 7,628 | 7,046 | 0 | same |
| `subset` | 1,822 | 1,240 | 0 | same |
| `union` | 746 | 164 | 0 | same, 105 of them as one 18-night arc |

## Cost

Each detection is linked in about `window_nights/step_nights` windows, so a step of one night costs about 14 times
a single pass. Larger steps are cheaper, but an object needs `min_nights` nights inside one window to be found.
For a 14-night window, a step of 1 to 3 nights is a good compromise. `--workers` distributes whole windows
over CPU processes. On a GPU, windows run one after another.

## Output columns

Rolling runs add these columns to the [output format](../data/output.md):

| Column | Meaning |
| --- | --- |
| `window_start`, `window_end` | First and last night label of the window, or of the joined windows. |
| `n_windows` | Number of windows that found this detection set (summed for joined arcs). |
| `n_merged` | Number of linkages joined into this arc (`union` only; 1 if not joined). |
