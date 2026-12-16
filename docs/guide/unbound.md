# Unbound objects: comets and interstellar objects

By default the linker keeps only arrows whose heliocentric speed is below the escape speed,
$v^2 < 2GM/r$ (the admissible-region cut). This removes many false arrows, and it is right for asteroids. It also
removes interstellar objects (ISOs) and hyperbolic comets, and near-parabolic comets sit right at the cut.

Everything after the cut works for unbound orbits too: the two-body propagation uses universal variables (all conic
types), the χ² fit uses that propagation, `orbits` writes negative `a` and the hyperbolic mean anomaly, and
`pipeline`/`find-orb` keep unbound fits with `--allow-unbound`.

## A dedicated search

Keep the main search as it is and run a separate search for unbound objects. It needs three settings:

| Setting | Why |
| --- | --- |
| `--vinf-max KM_S` | admits arrows with $v^2 < 2GM/r + v_\infty^2$. 0 (default) is bound only. |
| `--rdot-max`, `--n-rdot` | the default grid stops at ±0.02 au/day (35 km/s). An ISO at 1 au with 100 km/s excess speed moves radially at up to ~0.063 au/day. Keep the ṙ step similar (~0.005 au/day). |
| `--ratemax-deg` | close, fast ISOs move more than the default 3°/day on the sky. |

```bash
heliolinc3d-gpu link det.parquet -o iso_links.parquet --vinf-max 150 \
    --r-min 0.5 --r-max 4 --n-r 24 --rdot-max 0.06 --n-rdot 25 --ratemax-deg 6
```

`--vinf-max` also widens the speed bound of the one-time tracklet pre-selection, so the pre-selection stays a
superset of what the hypotheses admit.

## How much it helps

Synthetic opposition field, 8 nights over 14 days, 200 main-belt objects, 20 NEOs, 60 ISOs with 40 to 100 km/s excess
speed placed 0.1 to 1.5 au from the observer (32 of them findable on ≥ 3 nights), 200 false detections per visit.
Counts at χ²_red < 3, CPU:

| Search | Hypotheses | Time | ISOs | MBAs | NEOs | Impure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default grid, bound, rate ≤ 3°/d | 180 | 4 s | 20/32 | 200/200 | 20/20 | 1 |
| default grid, bound, rate ≤ 6°/d | 180 | 4 s | 22/32 | 200/200 | 20/20 | 1 |
| wide ṙ grid, bound, rate ≤ 6°/d | 600 | 6 s | 24/32 | 200/200 | 20/20 | 1 |
| wide ṙ grid, `--vinf-max 150`, rate ≤ 6°/d | 600 | 9 s | **32/32** | 200/200 | 20/20 | 2 |
| wide ṙ grid, `--vinf-max 150`, rate ≤ 3°/d | 600 | 10 s | 25/32 | 200/200 | 20/20 | 2 |

All three settings are needed. All ISO linkages of the dedicated search fit as hyperbolic orbits (median fitted excess
speed 51 km/s).

The default search still finds many unbound objects on short arcs: over two weeks a hyperbolic path on the sky is
matched well enough by a bound arrow at another distance, and the χ² fit, which has no bound constraint, then finds
the hyperbolic orbit. In an easier field (ISOs 0.3 to 4 au away, 10 to 60 km/s, and 40 comets with |1/a| < 0.002/au)
the default search found 37/37 ISOs and 36/36 comets. The dedicated search matters for close, fast objects.

The cost is more admitted arrows (here 5.5 times as many as the default search), so more work and more candidate
clusters. On real data most false tracklets have high rates, so expect a larger increase in false candidates than
in this test, and keep the χ² and motion cuts of the main search.

## Simulating

`simulate --n-iso N --n-comet N` (or `make_synthetic(n_iso=, n_comet=, iso_vinf_kms=, iso_rho_au=, comet_inv_a=)`)
adds ISOs (`I...`) and near-parabolic comets (`C...`) to the synthetic field, and `evaluate` reports them as their
own classes. The comets are point sources on two-body orbits: no coma, no non-gravitational forces.
