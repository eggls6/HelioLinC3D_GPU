# Input data

`HelioLinC` and `heliolinc3d-gpu link` take one table with one row per detection.

| Column | Unit | Required | Meaning |
| --- | --- | --- | --- |
| `obsId` | – | yes | Unique id, any type. Output linkages list these ids. |
| `time` | MJD (TDB) | yes | Time the observation was received at the observer. |
| `RA`, `DEC` | deg | yes | Astrometric (ICRF) right ascension and declination. |
| `night` | int | yes | Observing-night label. Tracklets only pair detections with the same label. |
| `x_obs`, `y_obs`, `z_obs` | au | yes | **Heliocentric ecliptic J2000** position of the observer at `time`. |
| `station` | int | no | Station id (default 0). See [multiple stations](multi-station.md). |
| `sigma_arcsec` | arcsec | no | Astrometric 1-σ per coordinate (default 0.1). Used by the χ² fit. |

Other columns are ignored. `.csv`, `.csv.gz`, `.parquet` and `.pkl` files are accepted.

!!! warning "Observer positions are per detection"
    The code never looks up an ephemeris. Every row must carry the observer's position at that row's time,
    including Earth rotation for ground stations. This is also what makes [multi-station linking](multi-station.md)
    work.

## Computing observer positions

For a ground-based observatory, [astropy](https://www.astropy.org) is enough:

```python
import numpy as np, astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, get_body_barycentric

OBLIQUITY = np.radians(84381.448/3600)

def observer_helio_ecliptic(mjd_utc, lon_deg=-70.7494, lat_deg=-30.2446, height_m=2663):
    """Heliocentric ecliptic J2000 observer position [au] (default: Rubin Observatory)."""
    t = Time(mjd_utc, format='mjd', scale='utc')
    site = EarthLocation.from_geodetic(lon_deg*u.deg, lat_deg*u.deg, height_m*u.m)
    geo = site.get_gcrs(t).cartesian.xyz.to(u.au).value.T                  # geocentre -> site
    helio = (get_body_barycentric('earth', t) - get_body_barycentric('sun', t)).xyz.to(u.au).value.T
    x = helio + geo                                                         # ICRF-aligned, au
    ce, se = np.cos(OBLIQUITY), np.sin(OBLIQUITY)
    return np.stack([x[:, 0], ce*x[:, 1] + se*x[:, 2], -se*x[:, 1] + ce*x[:, 2]], axis=1)

df[['x_obs', 'y_obs', 'z_obs']] = observer_helio_ecliptic(df.time_utc.values)
df['time'] = Time(df.time_utc.values, format='mjd', scale='utc').tdb.mjd
```

For better accuracy, use `solar_system_ephemeris.set('de440')`, or SPICE kernels. For a spacecraft, take its
heliocentric position from its SPK kernel or from JPL Horizons, and rotate it to ecliptic J2000 in the same way.

## Nights

`night` only controls which detections may pair. For a ground station, use the local night, for example
`floor(mjd + lon_east_deg/360 - 0.5)`, which changes label at local noon. For a space telescope, choose any grouping that keeps tracklet partners
together. Linkages must span at least `min_nights` (default 3) distinct labels.

## Window

All detections in one table are linked together, with \(t_\mathrm{ref}\) at the middle of the window by default.
The validation runs used 14-day windows. Longer windows give more nights but make the arrows of
non-circular orbits spread further. Split long surveys into overlapping windows and merge the linkages.
