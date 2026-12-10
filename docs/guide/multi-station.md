# Multiple observing stations

Heliocentric \((r, \dot r)\) hypotheses do not depend on the observer. A hypothesis is a sphere around the Sun,
and any station's line of sight can be projected onto it. So detections from Earth, a spacecraft at Sun–Earth L2,
or several ground sites can be linked in one run.

## What you need

- `x_obs, y_obs, z_obs` for every detection, from that detection's own station
  (see [input data](../data/input.md#computing-observer-positions)).
- A `station` column with an integer id per observatory.
- A realistic `sigma_arcsec` per detection, if the stations have different astrometric quality.

That is all. Projection, light time, the rate cut (which includes \(\lvert \mathbf o_j - \mathbf o_i \rvert\)) and
the χ² fit already use each detection's own observer.

## Tracklets per station or across stations

By default, tracklets pair detections of the **same station** in the same night. A linkage can still combine
tracklets from different stations, because their arrows meet in phase space. That is usually enough.

`cross_station=True` (`--cross-station`) also forms pairs **between** stations. This helps when each station sees
an object only once per night, for example a single visit from each of Earth and L2. The angular search is widened
by the parallax `max_baseline/rho_floor`:

```python
L = hg.HelioLinC(df, cross_station=True, max_baseline=0.011,       # Earth–L2 is about 0.01 au
                 tracklet_kw=dict(rho_floor=0.5))                   # objects farther than 0.5 au
```

```bash
heliolinc3d-gpu link det.csv --cross-station --max-baseline 0.011 --rho-floor 0.5
```

Each detection of a cross-station pair is projected from its own observer, so parallax goes into the arrow
correctly instead of being treated as motion.

!!! tip
    Cross-station pairs cost more: 75,000 tracklets instead of 2,600 in the [two-station example](../examples/two-stations.md).
    Turn them on only if your cadence needs them.

## Same night, different stations

`night` is only a pairing label. If two stations should never pair, give them different `night` values, or
leave `cross_station` off. A spacecraft does not have nights: group its detections into blocks that hold tracklet
partners, for example 12-hour blocks.
