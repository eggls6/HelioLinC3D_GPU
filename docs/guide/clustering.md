# Clustering

Arrows propagated to \(t_\mathrm{ref}\) are points \((\mathbf x, \tau\mathbf v)\) in six dimensions.
DBSCAN with radius \(\epsilon\) and `min_samples` finds the clusters.

| Option | CLI | Default | Meaning |
| --- | --- | --- | --- |
| `cr` | `--cr` | 0.002 au | Clustering radius at 1 au topocentric range. |
| `rho_scaled_radius` | `--cr-scale down\|range\|off` | `down` | `down`: \(\epsilon = c_r \min(1, \operatorname{median}\rho)\) per hypothesis and root. `range`: \(\epsilon = c_r \operatorname{median}\rho\), for distant objects. `off` (or `--fixed-radius`): \(\epsilon = c_r\). |
| `tscale` | `--tscale` | window/4 | \(\tau\) in days. It sets how velocities compare with positions. |
| `min_samples` | `--min-samples` | 3 | Arrows needed for a core point. |
| `min_nights` | `--min-nights` | 3 | Distinct nights needed in a linkage. |
| `split_levels` | `--split-levels` | 3 | Re-cluster a cluster that holds two detections of one exposure with half the radius, up to this many times. |

## Why scale the radius with range

An error \(\delta\theta\) in angle becomes a position error \(\rho\,\delta\theta\). At \(\rho = 0.1\) au, every
arrow is within 0.002 au of its neighbours, whichever object it belongs to. A fixed radius then puts
everything into one giant cluster. Scaling \(\epsilon\) with the median range of the hypothesis keeps the
angular tolerance constant.

The same argument holds beyond 1 au: at \(\rho = 40\) au, 0.1″ of noise is 2×10⁻⁵ au per detection, and the arrows
of one TNO spread over about 0.01 au at \(t_\mathrm{ref}\), five times the default radius. The default `down`
caps \(\epsilon\) at \(c_r\), which suits the main belt and NEOs; `--cr-scale range` lets it grow with range
for outer Solar System searches. See [Outer Solar System](outer.md).

Scaling per arrow, by dividing coordinates by \(\rho\), was also tried. It halved the recovery of close NEOs,
because it distorts the geometry of the cluster.

## Splitting impossible clusters

DBSCAN chains neighbours, so a large radius joins the arrows of nearby objects into one cluster that then fails
the orbit fit. A cluster that holds two different detections taken in the same exposure cannot be one object.
Such a cluster is clustered again with ε/2, and its parts again with ε/4, up to `split_levels` times. On Rubin PPDB
survey data this raised completeness at `--cr 0.004` from 78 % to 93 % and cut the candidates at the default
radius by half. See [Purity and dense cadence](purity.md).

## Algorithm

`cluster.dbscan` finds all pairs closer than \(\epsilon\) with a uniform grid hash:

1. Pick the three columns with the largest spread (usually two positions and one velocity), compute each
   point's cell \(\lfloor \cdot/\epsilon \rfloor\) in them, and sort by cell key.
2. For each of the 14 half-stencil neighbour cells, find candidates with `searchsorted` and test the full 6-D distance.
3. Points with at least `min_samples − 1` neighbours are core points. Connected components of core–core edges
   form clusters, and border points join a neighbouring core's cluster.

There are no trees and no per-point Python loops, so this runs on CuPy. On the CPU it is 3 to 12 times
faster than scikit-learn and gives the identical partition (tested).

If one hypothesis produces more than 30 million neighbour pairs, it is skipped, and
`linker.stats['skipped']` counts it. This usually means \(\epsilon\) is too large for that hypothesis.
