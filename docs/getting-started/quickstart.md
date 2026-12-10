# Quickstart

This page links a small synthetic survey from the command line. It takes a few seconds on a laptop CPU.

## 1. Simulate a survey

```bash
heliolinc3d-gpu simulate demo.csv
```

This writes 4,921 detections of an 8°×8° opposition field. It has 200 main-belt objects, 20 NEOs and 200 false
detections per visit. The field is observed on 6 nights over 12 days with two visits per night. The `obj` column
holds the truth (`M…`, `N…`, `FD`), which only `evaluate` uses.

## 2. Link

```bash
heliolinc3d-gpu link demo.csv -o linkages.csv --workers 3
```

```text
Backend(numpy/CPU) x 3 processes: 1330 tracklets; 180 hypotheses
hypotheses done in 1s; 1062 unique candidates; chi2 refinement ...
wrote 1062 linkages to linkages.csv (chi2 3s, total 4s)
```

The default grid has 180 hypotheses: 20 values of \(r\) from 0.8 to 4 au, times 9 values of \(\dot r\) within
±0.02 au/day. With a GPU present, the same command runs on it automatically. `--device cpu` forces the CPU.

## 3. Look at the result

`linkages.csv` has one row per candidate linkage, sorted by reduced χ², best first:

| obsIds | n_obs | n_nights | r | rdot | chi2_red | x … vz | epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1690 2102 2517 2937 3355 3770` | 6 | 3 | 3.38 | 0.010 | 0.063 | state at `epoch` | 61000.0 |

See [output](../guide/output.md) for every column.

## 4. Score it against the truth

```bash
heliolinc3d-gpu evaluate demo.csv linkages.csv
```

```text
 chi2_red <  clusters  impure     MBA   NEO
        inf      1062      55 200/200 20/20
      100.0      1005       0 200/200 20/20
       10.0      1004       0 200/200 20/20
        3.0       995       0 200/200 20/20
```

Every object is found. The 55 mixed clusters all have χ²<sub>red</sub> > 100. For science runs, cut with
`--chi2-max 10` and take the best-ranked linkage per detection.

## The same in Python

```python
import heliolinc3d_gpu as hg

df = hg.make_synthetic(seed=1)                       # or your own DataFrame
linker = hg.HelioLinC(df, cr=0.002)                  # builds tracklets once
result = linker.run(hg.hypothesis_grid())            # sorted by chi2_red
print(hg.evaluate(df, result))
good = result[result.chi2_red < 10]
```

Next, read [how it works](how-it-works.md) or prepare [your own data](../guide/input-data.md).
