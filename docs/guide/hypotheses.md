# Hypotheses

A hypothesis is a pair \((r, \dot r)\): heliocentric distance [au] and radial velocity [au/day] at
\(t_\mathrm{ref}\). Every hypothesis is linked independently, so the grid controls both completeness and run time.

```python
hg.hypothesis_grid(r_min=0.8, r_max=4.0, n_r=20, rdot_max=0.02, n_rdot=9)   # 180 hypotheses (default)
```

\(r\) is log-spaced, because the tolerance on \(r\) grows with distance. \(\dot r\) is uniform. On the command
line, use `--r-min --r-max --n-r --rdot-max --n-rdot`. In Python, any iterable of `(r, rdot)` works, so
you can use hand-made or adaptive grids.

## Choosing the grid

| Population | r [au] | \(\dot r\) [au/day] | Notes |
| --- | --- | --- | --- |
| Main belt | 1.8–4.0 | ±0.006 | 3–5 values of \(\dot r\) suffice. |
| NEOs | 0.8–2.0 | ±0.02 | Denser sampling in both. Needs both roots for \(r < 1\). |
| Jupiter Trojans, Hildas | 3.5–6 | ±0.004 | |
| TNOs | 30–60 | ±0.001 | Rates are slow, but above the default `ratemin_deg`. |

Because \(r(t)\) follows the radial Kepler equation, a hypothesis stays accurate over the whole window even for
NEOs with large \(\ddot r\). There is no third grid dimension for acceleration.

## Roots

For \(r\) smaller than the observer's distance from the Sun, a line of sight can cross the sphere twice. `roots=(1, -1)`
(default) tests both, which roughly doubles the work for \(r < 1\) au and changes nothing above.
`roots=(1,)` keeps only the far root.

## Hypotheses through the observer

A hypothesis whose \(r(t)\) crosses the observer's distance from the Sun \(R\) during the window, which happens when
\(|r_0 - R| < |\dot r|\,\Delta t_{\max}\), puts its sphere through the observer. Near opposition the range is then
\(\rho \approx |r(t) - R|\), a few hundredths of an au on the nights closest to the crossing. At such ranges almost
every false tracklet implies a slow, bound object close to Earth, and the arrows crowd into a small volume, so these
hypotheses can take far longer than their neighbours (with the grid \(r\) 0.5–8 au × 34 and \(\dot r\) ±0.02 au/day
× 9 on a 14-night window, about 15 of 306). `--rho-min AU` (`HelioLinC(rho_min=)`) drops arrows with a detection
closer than that to the observer. The default 0 keeps everything. 0.02 au (about 8 lunar distances) only loses objects
that close (temporarily captured "minimoons" and Earth co-orbitals); 0.05 au removes more of the cost and also loses
slow close approachers.

## Reference epoch

`tref` defaults to the middle of the window. All arrows are propagated there, and the output states are given there.
