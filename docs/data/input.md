# Input format

`HelioLinC` and `heliolinc3d-gpu link` take one table with **one row per detection**. Rows can be in any order.
Columns not listed here are ignored, so you can keep survey metadata such as magnitudes or visit ids in the same
table.

## Columns

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `obsId` | any hashable (int or str) | – | yes | Unique identifier of the detection. Output linkages refer to detections by these ids, so they must be unique. |
| `time` | float64 | MJD (TDB) | yes | Time at which the light was received by the observer. The code computes emission times itself, so do not correct for light time. |
| `RA` | float64 | deg | yes | Astrometric right ascension (ICRF), 0 ≤ RA < 360. |
| `DEC` | float64 | deg | yes | Astrometric declination (ICRF), −90 ≤ DEC ≤ 90. |
| `night` | int | – | yes | Observing-night label. Only detections with the same label (and, by default, the same `station`) can form a tracklet. Linkages need at least `min_nights` distinct labels. |
| `x_obs`, `y_obs`, `z_obs` | float64 | au | yes | Observer's **heliocentric ecliptic J2000** position at `time`. For ground stations this includes the topocentric offset (Earth rotation). |
| `station` | int | – | no (default 0) | Observing-station id. See [multiple stations](../guide/multi-station.md). |
| `sigma_arcsec` | float64 | arcsec | no (default 0.1) | Astrometric 1-σ uncertainty per coordinate. It weights the χ² fit, and a realistic value makes χ²<sub>red</sub> ≈ 1 for real objects. |

Truth columns, such as `obj` in the [synthetic surveys](../examples/synthetic.md), are only read by `evaluate`.

## Example

A CSV file, as written by `heliolinc3d-gpu simulate`. `obj` is a truth column that the linker ignores.

```text
obsId,obj,time,RA,DEC,night,station,x_obs,y_obs,z_obs,sigma_arcsec
0,M00000,60994,0.1746286075,2.367248698,0,0,0.9946781062,-0.103031379,0,0.1
1,M00001,60994,5.432797696,0.5822716185,0,0,0.9946781062,-0.103031379,0,0.1
2,M00002,60994,2.866167206,-5.579667936,0,0,0.9946781062,-0.103031379,0,0.1
3,M00003,60994,3.133909547,-0.1266289643,0,0,0.9946781062,-0.103031379,0,0.1
```

## File formats

| Extension | Reader | Notes |
| --- | --- | --- |
| `.csv`, `.csv.gz` | `pandas.read_csv` | Header row required, comma-separated. |
| `.parquet`, `.pq`, `.parq`, or a directory | `pandas.read_parquet` | Needs `pyarrow`. Fastest for large windows, and keeps types. A directory is read as one parquet dataset. Files without an extension are recognised by their magic bytes. |
| `.pkl`, `.pickle` | `pandas.read_pickle` | A pickled DataFrame. |

In Python, pass any pandas DataFrame with these columns to `HelioLinC`.

## Checks before linking

- **Unique `obsId`.** Duplicate ids make linkages ambiguous.
- **No missing values** in the required columns. Drop or fill rows with NaN first.
- **Times in TDB.** UTC differs from TDB by about 69 s, which matters at the arcsecond level for fast NEOs.
- **Observer position at the same instant as `time`.** One mismatched row shifts that detection by the observer's
  motion, about 30 km/s × the error.
- **Ecliptic, not equatorial, observer vectors.** Equatorial vectors are a common mistake: Earth's \(z\) is then
  up to 0.4 au instead of near 0.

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
`floor(mjd + lon_east_deg/360 - 0.5)`, which changes label at local noon. For a space telescope, choose any
grouping that keeps tracklet partners together, for example 12-hour blocks.

## Window

All detections in one table are linked together, with \(t_\mathrm{ref}\) at the middle of the window by default.
The validation runs used 14-day windows. Longer windows give more nights but make the arrows of non-circular orbits
spread further. For longer data sets, use [rolling windows](../guide/rolling.md) (`--window-nights 14 --step-nights 1`),
which link overlapping windows and merge the linkages.
