# How it works

HelioLinC ([Holman et al. 2018](../references.md#heliolinc-and-heliolinc3d)) turns the six-dimensional linking
problem into many two-dimensional ones. Assume a heliocentric
distance \(r\) and radial velocity \(\dot r\) at a reference epoch \(t_\mathrm{ref}\). Then every pair of
detections from the same night (a *tracklet*) gives a full heliocentric state, called an *arrow*. Propagate all
arrows to \(t_\mathrm{ref}\). Arrows of the same object land in the same place in phase space, and a
clustering step finds them. Repeat this over a grid of hypotheses and keep the best clusters.

HelioLinC3D_GPU keeps this design, in the HelioLinC3D form ([Eggl et al. 2020](../references.md#heliolinc-and-heliolinc3d);
[Heinze et al. 2022](../references.md#heliolinc-and-heliolinc3d); [Cornwall et al. 2026](../references.md#citing-heliolinc3d_gpu)). It changes where the work happens and adds the physics that matters for NEOs
and for precise data.

## 1. Tracklets, once

Detection pairs from the same night and the same station are found once per night, exposure pair by exposure
pair with a KD-tree on unit vectors, in parallel over nights. The default limits follow the paper: 5 min to 2 h apart, at 0.001 to 3 deg/day.
See [tracklets](../guide/tracklets.md).

Each hypothesis then applies a cheap, vectorised cut to this fixed list. Write \(\hat u\) for a unit line of
sight, \(\mathbf o\) for an observer position and \(\rho_\mathrm{min}\) for the smallest topocentric range the
hypothesis allows. A pair can only belong to a heliocentrically bound object if

\[
\rho_\mathrm{min}\,\lvert \hat u_j - \hat u_i \rvert \;\le\; v_\mathrm{esc}(r_\mathrm{min})\,\Delta t + \lvert \mathbf o_j - \mathbf o_i \rvert .
\]

The code applies 10% margins to \(\rho_\mathrm{min}\) and \(r_\mathrm{min}\). The original code rebuilds the pairs
for every hypothesis, which took 85–90% of its run time.

## 2. Projection onto the hypothesis sphere

For each detection, the distance at its own time comes from the radial Kepler equation:

\[
\ddot r = -\frac{GM}{r^2} + \frac{h^2}{r^3}, \qquad r(t_\mathrm{ref}) = r_0,\ \dot r(t_\mathrm{ref}) = \dot r_0 .
\]

By default it is solved exactly (`--radial sundman`, see [Light time and radial motion](../guide/light-time.md));
`--radial rk4` integrates it with Runge–Kutta steps instead. The specific angular momentum \(h\) starts at the
circular value \(\sqrt{GM r_0}\).
Each arrow then replaces it with its own \(\lvert \mathbf P \times \mathbf v \rvert\), `sc_iter` times. This is the
*self-consistent hypothesis*: the assumed \(r(t)\) agrees with the orbit that the arrow implies. A fixed
\(\ddot r\), or none at all, is wrong for NEOs, whose radial acceleration changes quickly.

The heliocentric position is \(\mathbf P = \mathbf o + \rho\,\hat u\), where \(\rho\) solves \(\lvert \mathbf P\rvert = r\):

\[
\rho_\pm = -\hat u\cdot\mathbf o \pm \sqrt{(\hat u\cdot\mathbf o)^2 - \lvert\mathbf o\rvert^2 + r^2}.
\]

Both roots are tested (`roots=(1, -1)`). The near root \(\rho_-\) exists only for \(r < \lvert\mathbf o\rvert\),
which is where many NEOs are. A line of sight that misses the sphere is dropped. The original code passed these
on as NaN.

**Light time.** The object was at \(\mathbf P\) at the emission time \(t' = t - \rho/c\), not at \(t\). The code
iterates \(r(t')\), \(\rho\) and \(t'\) twice. Arrow velocities and the propagation both use \(t'\).
See [light time](../guide/light-time.md).

## 3. Admissible arrows and propagation

The arrow velocity is \(\mathbf v = (\mathbf P_j - \mathbf P_i)/(t'_j - t'_i)\). Arrows with
\(v^2 \ge 2GM/r\) are not bound to the Sun and are dropped. This cut comes from the admissible region
([Milani et al. 2004](../references.md#orbit-determination-from-short-arcs)), as used in systematic ranging
([Farnocchia et al. 2015](../references.md#orbit-determination-from-short-arcs)). The remaining arrows are propagated to \(t_\mathrm{ref}\) with a vectorised universal-variable Kepler
solver ([Danby 1988](../references.md#numerical-methods); Laguerre iteration after
[Conway 1986](../references.md#numerical-methods)) that handles every conic.

## 4. Clustering

Arrows are clustered in \((\mathbf x, \mathbf v\,\tau)\), with \(\tau\) = `tscale` (a quarter of the window by
default). The algorithm is DBSCAN ([Ester et al. 1996](../references.md#numerical-methods)) on a uniform grid hash. Neighbour search is sort plus `searchsorted` over the
27 adjacent cells, and clusters are sparse connected components. This is pure array code, so it runs unchanged on
the GPU, and it gives the same partition as scikit-learn.

Arrows at small topocentric range always crowd together, because a small range turns any angular motion into
a small physical displacement. So the radius is scaled: \(\epsilon = c_r \min(1, \operatorname{median}\rho)\).
See [clustering](../guide/clustering.md).

## 5. Mean state, merge, χ²

Each cluster gets a trimmed mean state and a spread. An optional limit on the spread removes loose clusters.
Candidates from all hypotheses and both roots are merged by their exact detection set. The copy kept is the
one with the smallest spread relative to its own clustering radius.

Finally, every candidate is fitted at once with batched Levenberg–Marquardt
([Levenberg 1944; Marquardt 1963](../references.md#numerical-methods)), as in Cornwall et al. (2026). The model is two-body motion with
light time, the observer is each detection's own, and residuals are in the tangent plane. The output is
sorted by \(\chi^2/\mathrm{dof}\). See [ranking](../guide/ranking.md).

## What runs where

| Stage | Device | Notes |
| --- | --- | --- |
| Reading data, tracklets | CPU | Once per night, parallel over nights; KD-tree. |
| Per-hypothesis cut, projection, propagation, clustering, statistics | `xp` (GPU or CPU) | Everything inside the hypothesis loop. |
| Grouping cluster members into detection sets | CPU | Small arrays. |
| χ² fit | `xp` | All candidates in one batch. |
