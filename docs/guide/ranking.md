# Mean-state filtering and χ² ranking

## Mean state

For each cluster, `stats.trimmed_mean_var` computes, for every phase-space coordinate:

- a **trimmed mean**, dropping `trim` (default 25%) of each tail, which is robust to a stray arrow, and
- the **sample variance**.

The position spread `var_pos` is the norm of the three position variances [au²], and `var_vel` is the same for
velocities. The mean state seeds the χ² fit.

`mean_state_var_limit` (`--var-limit`) drops clusters with `var_pos` above the limit. This prunes early, before
the fit. It is off by default, because the χ² cut is stronger. Use it to save fit time when there are
millions of candidates.

## Merging hypotheses

The same detection set often appears under many hypotheses. `HelioLinC.merge` keeps one copy per exact set: the
one with the smallest `var_pos/ε²`. Normalising by the clustering radius matters. Without it, hypotheses with
small range would win, because their arrows always look tight, and their mean states fit badly. Different
subsets of an object's detections remain separate candidates.

## χ² fit and ranking

`chi2.refine` fits all candidates together. It runs Levenberg–Marquardt
([Levenberg 1944; Marquardt 1963](../references.md#numerical-methods)) on the six-dimensional state at
\(t_\mathrm{ref}\). The model is two-body motion, iterated for light time, using each detection's own observer.
Residuals are measured in the tangent plane of each observed direction and weighted by `sigma_arcsec`. The
normal equations of all clusters are accumulated with one `bincount` per term, so the whole fit is a handful
of array operations per iteration. Light time is applied as a second-order Taylor step after one Kepler
propagation.

\[
\chi^2 = \sum_k \frac{(\hat u_\mathrm{pred} \cdot \mathbf e_{1,k})^2 + (\hat u_\mathrm{pred} \cdot \mathbf e_{2,k})^2}{\sigma_k^2},\qquad
\chi^2_\mathrm{red} = \chi^2 / (2n_\mathrm{obs} - 6).
\]

The output is sorted by `chi2_red`. Real linkages with correct uncertainties have \(\chi^2_\mathrm{red} \approx 1\),
while mixed clusters land at 10²–10⁶.

The command line keeps linkages with \(\chi^2_\mathrm{red}\) < 10 (`--chi2-max`) and, for arcs spanning exactly 3
nights, < 2 (`--chi2-max-3night`). On noiseless Rubin PPDB data every mixed linkage below 10 was a 3-night arc:
two tracklets of one asteroid and one of another that happen to lie on one two-body orbit. These cuts assume
calibrated errors (`ppdb --sigma-floor 0.05`). Pass a negative value to switch a cut off. See
[Purity and dense cadence](purity.md).

| Cut | Use |
| --- | --- |
| none | Diagnostics. Includes everything the clustering found. |
| `--chi2-max 100` | Generous. Removes nearly all false links on the validation sets. |
| `--chi2-max 10` | Recommended starting point. |
| `--chi2-max 3` | Strict. Use only if `sigma_arcsec` is realistic. |

!!! note "Convergence"
    Linkages found under a poor hypothesis start far from their orbit, sometimes over 1 au in range, and need
    many iterations. The default allows up to 100 (`chi2_iters`). Each cluster stops once a step improves its χ²
    by less than 1e-7, and a rejected step costs one residual evaluation instead of seven. On the LSST-like
    test, going from 30 to 100 iterations raised main-belt recovery at \(\chi^2_\mathrm{red} < 10\) from 93% to 96%,
    with the same number of impure clusters.

## Removing duplicates and subsets

The output can hold overlapping linkages, for example the same object with and without one night. A simple
policy is to walk the table in χ² order and accept a linkage only if none of its detections is already used.
