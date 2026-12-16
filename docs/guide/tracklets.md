# Tracklets

Tracklets are pairs of detections \((i, j)\), with \(t_i < t_j\), from the same `night`. They are built once, when
`HelioLinC` is constructed, on the CPU. Since 0.2.23 the search goes exposure pair by exposure pair: for two
exposures of one night that are between `dtmin` and `dtmax` apart and whose footprints can hold a pair, a KD-tree
query finds the pairs within the largest rate times their time difference. Neighbours in the same exposure, which
dominate a plain radius search in dense fields, are never visited. Nights run in parallel
(`--tracklet-workers`, all CPUs by default; `tracklet_workers` in the API). With `--window-nights` the tracklets of
all nights are built once, before the first window, and every window reuses those of its nights.

| Keyword (`tracklet_kw`) | CLI | Default | Meaning |
| --- | --- | --- | --- |
| `dtmin` | `--dtmin` | 5 min | Smallest time between the two detections [day]. |
| `dtmax` | `--dtmax` | 2 h | Largest time between the two detections [day]. |
| `ratemax_deg` | `--ratemax-deg` | 3 | Largest angular rate [deg/day]. Raise for close NEOs. |
| `ratemin_deg` | `--ratemin-deg` | 0.001 | Smallest angular rate [deg/day]. |
| `rho_floor` | `--rho-floor` | 0.05 au | Closest range assumed for the cross-station parallax widening. |

```python
L = hg.HelioLinC(df, tracklet_kw=dict(ratemax_deg=10, dtmax=3/24))
print(L.ntracklets, L.t_tracklets)
```

All pairs within the limits are kept. If one detection has several partners, every pair becomes an arrow, so
there is no greedy choice. A pair is used in a hypothesis only if it passes the rate bound in
[how it works](../getting-started/how-it-works.md#1-tracklets-once).

## Cross-station pairs

With `cross_station=True`, detections from different stations in the same night can also pair. The search radius
is widened by the largest parallax, `max_baseline/rho_floor`. Each detection is still projected from its own
observer, so a parallax between stations is handled exactly. See [multiple stations](multi-station.md).

!!! tip "Cost"
    Widening by `max_baseline/rho_floor` can be degrees. For Earth plus L2 (`max_baseline=0.011`),
    `rho_floor=0.05` widens the search by 12.6°, and the number of pairs explodes in a dense field.
    Use `rho_floor=0.5` unless you need very close objects.
