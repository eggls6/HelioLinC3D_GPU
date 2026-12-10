---
hide:
  - navigation
---

<div class="hl-hero" markdown>
<img src="assets/logo.svg" alt="HelioLinC3D_GPU logo">
<div markdown>
<h1>Link asteroid detections from large surveys, on CPU or GPU</h1>

A survey telescope sees each asteroid only as a moving dot, a few times per night, and never knows which
dot is which. **HelioLinC3D_GPU** solves this *linking* problem: it finds the detections from different nights
that belong to the same object, so that each group can be turned into an orbit and a discovery. It does this by
trying many guesses of how far the object is from the Sun, and keeping the groups of detections that line up on a
single orbit. It is built for data sets the size of the Vera C. Rubin Observatory's LSST, and it runs on CPUs or
GPUs.
</div>
</div>

```bash
pip install "heliolinc3d-gpu[gpu] @ git+https://github.com/eggls6/HelioLinC3D_GPU"
heliolinc3d-gpu simulate demo.csv
heliolinc3d-gpu link demo.csv -o linkages.csv
heliolinc3d-gpu evaluate demo.csv linkages.csv
```

[Install](getting-started/installation.md){ .md-button .md-button--primary }
[Run the quickstart](getting-started/quickstart.md){ .md-button }
[Browse the options](reference/cli.md){ .md-button }

## From detections to ranked linkages

```mermaid
flowchart LR
  A["Detections<br/>RA, Dec, t, observer"] --> B["Tracklets<br/>built once"]
  B --> C{"For each (r, ṙ)<br/>hypothesis"}
  C --> D["Project to the sphere<br/>both roots, light time,<br/>self-consistent r(t)"]
  D --> E["Propagate arrows<br/>to t_ref"]
  E --> F["Cluster in 6-D<br/>grid-hash DBSCAN"]
  F --> G["Mean-state filter"]
  G --> H["Merge all hypotheses"]
  H --> I["Batched χ² fit<br/>and ranking"]
```

<div class="grid cards" markdown>

-   :material-vector-line: **Tracklets once, not once per hypothesis**

    ---

    Pairs are built once per window. Each hypothesis then keeps only the pairs that could be bound to the Sun
    at its distance, using a conservative rate bound.

-   :material-chart-bell-curve: **χ² ranking**

    ---

    Every candidate gets a two-body least-squares fit against its own detections. On LSST-like data,
    χ²<sub>red</sub> < 10 removes over 99% of false links.

-   :material-satellite-variant: **Multiple observer support**

    ---

    Each detection carries its own observer position, so Earth and Sun–Earth L2 data link together. Pairs
    can also be formed across stations.

-   :material-expansion-card: **One code path for CPU and GPU**

    ---

    All per-hypothesis work is array code written against `xp`, which is either NumPy or CuPy.
    Clustering uses sort, `searchsorted` and sparse connected components, with no tree search.

</div>

## Where to go next

- New here? Start with the [quickstart](getting-started/quickstart.md), then read [how it works](getting-started/how-it-works.md).
- To link your own survey, see the [input format](data/input.md), [hypotheses](guide/hypotheses.md) and the [output format](data/output.md).
- To cite this code, or for the papers it builds on, see [references](references.md).
- For Earth plus a spacecraft, see [multiple observing stations](guide/multi-station.md) and the [Earth plus L2 example](examples/two-stations.md).
- For a survey season, see [rolling windows](guide/rolling.md).
- For speed, see [running on a GPU](guide/gpu.md) and [scaling up](guide/scaling.md).
- For how well it works, see [validation](validation.md).
