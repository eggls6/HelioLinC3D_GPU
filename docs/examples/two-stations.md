# Earth plus L2

The same synthetic field, observed by Earth and by a second station 0.01 au farther from the Sun, roughly at
Sun–Earth L2. Each station takes two visits per night.

```bash
heliolinc3d-gpu simulate two.csv --stations 2 --seed 2
heliolinc3d-gpu link two.csv -o two_links.csv --workers 4
heliolinc3d-gpu evaluate two.csv two_links.csv
```

```python
import heliolinc3d_gpu as hg
df = hg.make_synthetic(stations=2, seed=2)
res = hg.HelioLinC(df).run(hg.hypothesis_grid())
print(hg.evaluate(df, res))
```

| Mode | Tracklets | Time (1 core) | χ²<sub>red</sub> < 10 | Impure at < 10 |
| --- | --- | --- | --- | --- |
| Per-station tracklets (default) | 2,572 | 9 s | 200/200 MBA, 20/20 NEO | 0 |
| `cross_station=True, max_baseline=0.011, rho_floor=0.5` | 75,125 | 17 s | 200/200 MBA, 20/20 NEO | 0 |

Per-station tracklets already link both stations into one orbit, because their arrows meet at
\(t_\mathrm{ref}\). Cross-station pairs are only worth their cost when a station sees an object once per night.

## Checking that linkages use both stations

```python
st = df.set_index('obsId').station
res['n_stations'] = [st.loc[list(i)].nunique() for i in res.obsIds]
print(res[res.chi2_red < 10].n_stations.value_counts())
```

The test suite (`tests/test_linking.py::test_two_stations_link_across`) checks that linkages containing both
stations reach \(\chi^2_\mathrm{red} < 3\).
