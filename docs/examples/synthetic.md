# Synthetic opposition field

`heliolinc3d_gpu.make_synthetic` simulates a small survey with known truth. Use it to try options, check an
installation, or test changes.

```python
import heliolinc3d_gpu as hg

df = hg.make_synthetic(
    n_mba=200, n_neo=20,                 # objects inside the field at tref
    nights=(0, 1, 3, 6, 9, 12),          # night offsets [days]
    visits_per_night=2, visit_gap=0.025, # two visits 36 min apart
    field_deg=8.0,                       # 16 deg x 16 deg around opposition
    false_per_visit=200,                 # uniform false detections
    sigma_arcsec=0.1, seed=1)
```

Orbits are drawn from simple main-belt and NEO-like distributions. NEOs have \(q < 1.3\) au and are within 1.5 au
of Earth. Positions include light time and Gaussian astrometric noise. The observer is on a circular orbit at 1 au.
This is enough to exercise the linker, but it is not a realistic survey: use real observer positions and
cadences for science (see [LSST cadence](lsst.md)).

## Link and score

```python
L = hg.HelioLinC(df)
res = L.run(hg.hypothesis_grid())
print(hg.evaluate(df, res))
```

```text
 chi2_red <  clusters  impure     MBA   NEO
        inf      1062      55 200/200 20/20
      100.0      1005       0 200/200 20/20
       10.0      1004       0 200/200 20/20
        3.0       995       0 200/200 20/20
```

`evaluate` counts an object as findable if it has detections on at least `min_nights` nights. A cluster is impure
if it mixes objects or contains a false detection.

## Things to try

- `light_time=False`, or `sc_iter=0`, to see what each feature contributes.
- `roots=(1,)` to see how many NEOs need the near root.
- `false_per_visit=2000` to stress the false-link filtering.
- `rho_scaled_radius=False` to see the radius problem at small ranges.
