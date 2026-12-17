# Outer Solar System: Centaurs, Trojans and TNOs

Distant objects need a search of their own. The main search (r up to 8 au, default options) does not find
them, for two reasons that do not matter for asteroids closer in:

1. **Clustering radius.** The arrows of one object spread in proportion to its range: 0.1″ of astrometric noise
   is 2×10⁻⁵ au per detection at 40 au, and about 0.01 au in position at \(t_\mathrm{ref}\) after propagation.
   By default the radius is \(c_r \min(1, \rho)\) = 0.002 au for every object beyond 1 au, so such arrows rarely
   form a cluster. `--cr-scale range` uses \(c_r\,\rho\) instead (0.08 au at 40 au), the same angular tolerance
   as for a main-belt asteroid.
2. **Velocity noise.** A tracklet of two detections 36 minutes apart gives a velocity error of about
   \(\rho\,\sqrt2\,\sigma/\Delta t\) ≈ 2 km/s at 40 au, a large fraction of the escape speed there (6.7 km/s).
   The bound-orbit test (`--vinf-max 0`) then rejects about half of a TNO's arrows. A small allowance,
   `--vinf-max 10` (km/s), keeps them.

On the other hand, distant objects move slowly, so the tracklet rate limit can be cut hard: at 8 au an object moves
at most about 0.1°/day, much less further out. In DP2 false tracklets follow roughly \((\text{rate}/3°\,\text{d}^{-1})^2\),
so `--ratemax-deg 0.15` keeps well under 1 % of them, and the search is cheap.

## Recommended options

```bash
heliolinc3d-gpu link detections.parquet -o outer.parquet --window-nights 30 --step-nights 30 \
    --r-min 8 --r-max 100 --n-r 25 --rdot-max 0.003 --n-rdot 5 \
    --ratemax-deg 0.15 --cr-scale range --vinf-max 10
```

125 hypotheses: r from 8 to 100 au, log-spaced (11 % apart), ṙ within ±0.003 au/day (±5 km/s). Jupiter Trojans
(5.2 au) belong to the main search (r up to 8 au). A window can be as long as the data: the radial motion is exact
(Sundman, see [Light time and radial motion](light-time.md)) and arcs of distant objects stay nearly linear.

## Synthetic test

`examples/outer/outer.py` simulates a field of 16°×16° on the ecliptic with 40 objects of each population: Jupiter Trojans (J, a = 5.2 au), Centaurs (K, a = 6–30 au,
q > 5.5 au), Saturn co-orbitals (S, a = 9.55 au; none are known), Uranus Trojans (U), Neptune Trojans (T), Plutinos
(P), classical Kuiper-belt objects (L, a = 42–47 au) and scattered-disk objects (X, a = 50–100 au, q > 30 au), plus
300 main-belt asteroids and 80 false detections per square degree. Circular Earth, two visits per night 36 minutes
apart, 0.1″ noise, light time. Objects found in a pure linkage with χ²<sub>red</sub> < 3, of 40:

| Setup | J | K | S | U | T | P | L | X | impure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Opposition, 15 nights in 29 d, r 8–60 × 20, default radius, bound only | 40 | 13 | 40 | 13 | 2 | 0 | 1 | 0 | 0 |
| same, r 8–60 × 60 (finer r) | 40 | 13 | 40 | 13 | 2 | 0 | 1 | 0 | 0 |
| same, ṙ × 21 (finer ṙ) | 40 | 13 | 40 | 13 | 2 | 0 | 1 | 0 | 0 |
| same, `--cr 0.01` | 40 | 40 | 40 | 40 | 40 | 39 | 40 | 4 | 0 |
| r 8–100 × 25, `--cr-scale range` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 34 | 0 |
| r 8–100 × 25, `--cr-scale range --vinf-max 10` (recommended) | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 0 |
| recommended, 500 false detections per deg² | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 0 |
| recommended, elongation 120°, 8 nights 4 days apart | 38 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 0 |
| recommended, elongation 90° (stationary point) | 20 | 40 | 40 | 40 | 40 | 40 | 40 | 38 | 0 |
| recommended, 7 nights in 14 days | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 0 |

A finer grid does not help: the radius is what limits. With the recommended options the best linkage of a distant
object covers 92–99 % of its nights. Jupiter Trojans found below r = 8 au are a bonus; they belong to the main
search. Main-belt asteroids near their stationary points (elongation 120°) also pass the rate cut and are linked;
they are real objects and are identified as known. Tested in `tests/test_outer.py`. Example: the recommended row is
`LKW='{"rho_scaled_radius": "range", "vinf_max": 0.0058}' python examples/outer/outer.py 180 8 100 25 0.003 5 0.15 0.002`
(`vinf_max` in au/day there).

## What a linkage can and cannot tell

A few weeks of data give a distant object's range and rough orbit, but not its semi-major axis to the precision
that shows a 1:1 mean-motion resonance. Linkages near a planet's L4 or L5 longitude (±60° from the planet) are
Trojan *candidates* until follow-up over months or years. Known objects are identified by the pipeline as usual.
Very bright objects such as Pluto (V ≈ 14) saturate in Rubin visits and are usually flagged.
