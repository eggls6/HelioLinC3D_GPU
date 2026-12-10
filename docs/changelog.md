# Changelog

## 0.2.6 (2026-12)

- Docs: new home-page introduction ("Linking asteroid detections from large surveys, on CPU or GPU").
- Docs: "See it in action", an animation of HelioLinC3D_GPU linking a simulated LSST field: nine pointings of
  the LSST focal plane (189 CCDs), six nights, blinking, tracklets, one distance hypothesis moving every tracklet to
  a common time, and the final linkages. It is a dependency-free canvas script
  (`docs/javascripts/linking-animation.js`); its data come from `examples/animation/make_animation_data.py`, which
  simulates, links and writes `docs/assets/linking-animation.json`.

## 0.2.5 (2026-12)

- Docs: University of Illinois Urbana-Champaign colours (Illini Blue and Orange) in light and dark mode.
- Docs: the package version and a "How to cite" link appear in the footer, read from `pyproject.toml` at build time.
- Docs: the home page explains the linking problem in plain terms. The feature cards are reduced to four, and
  "Many stations" is now "Multiple observer support".

## 0.2.4 (2026-12)

- **Rolling linking windows** for long data sets: `heliolinc3d-gpu link --window-nights 14 --step-nights 1`, or
  `hg.rolling(...)` in Python. Windows are linked independently, in parallel over `--workers`.
- Merging across windows with `--merge`: `exact` (identical sets), `subset` (drop contained linkages), and
  `union` (default). `union` joins overlapping linkages into one arc per object and refits a single two-body orbit.
- New output columns for rolling runs: `window_start`, `window_end`, `n_windows`, `n_merged`.
- New guide page: Rolling windows.

## 0.2.3 (2026-12)

- New **References** page, with the HelioLinC3D paper (Cornwall et al. 2026, AJ, submitted), a citation block, and the
  papers the code builds on. Methods pages cite them where they are used.
- New **Data formats** section, with detailed input and output format pages: column types, units, frames, examples,
  file formats and pitfalls. These replace the shorter guide pages.
- The "Reference" tab is renamed **API**.

## 0.2.2 (2026-12)

- Docs: the home-page flowchart now parses in Mermaid 11.

## 0.2.1 (2026-12)

- Renamed to HelioLinC3D_GPU: package `heliolinc3d_gpu`, command and pip name `heliolinc3d-gpu`, repository
  `eggls6/HelioLinC3D_GPU`, docs at https://eggls6.github.io/HelioLinC3D_GPU/.

## 0.2.0 (2026-12)

Faster on CPU and GPU, with identical candidate linkages. The LSST low-elongation box takes 4.2 minutes instead of 20.

- Radial motion integrated once per detection and once per arrow. Light time and the tracklet's second
  detection use Taylor steps. The hypothesis loop is 4× faster.
- The neighbour-search grid uses the three highest-spread phase-space columns, with up to 15× fewer candidate pairs.
- The Kepler solver exits early and computes Stumpff functions with fewer transcendental calls (2.4× faster).
- χ² fit: one propagation per residual evaluation, normal equations reused after rejected steps, and converged
  clusters drop out. 7.8× faster per iteration.
- Default fit iterations raised from 30 to 100. LSST box at χ²<sub>red</sub> < 10: MBA 2431 → 2506, NEO 193 → 202,
  impure clusters 23 → 24.

## 0.1.0 (2026-12)

First release of the standalone (r, ṙ) linker.

- Tracklets built once per window, with a per-hypothesis rate cut.
- Both sphere roots. Lines of sight that miss the sphere are dropped, not passed on as NaN.
- Light-time correction for projection, arrows and the fit.
- Self-consistent \(r(t)\) from the radial Kepler equation, with per-arrow angular momentum.
- Admissible-region cut (heliocentrically bound arrows only).
- Universal-variable propagation for all conics.
- Grid-hash DBSCAN with sparse connected components. Clustering radius scaled with topocentric range.
- Trimmed mean-state statistics and an optional spread limit.
- Scale-free merge across hypotheses (spread relative to the clustering radius).
- Batched Levenberg–Marquardt χ² fit and ranking.
- Per-detection observer positions, station ids, and optional cross-station tracklets.
- NumPy/SciPy and CuPy/cupyx backends.
- `heliolinc3d-gpu` command line (`simulate`, `link`, `evaluate`), synthetic surveys, and documentation.
