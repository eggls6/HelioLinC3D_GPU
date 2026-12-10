<p align="center"><img src="docs/assets/logo.svg" width="140" alt="heliolinc_gpu logo"></p>

# heliolinc_gpu

GPU-ready HelioLinC linking of asteroid detections with heliocentric (r, ṙ) hypotheses. It runs on
NumPy/SciPy, or on CuPy when a CUDA GPU is present. Light-time correction, self-consistent radial motion,
mean-state filtering, χ² ranking and multi-station support are built in.

**Documentation:** https://eggls6.github.io/heliolinc-gpu/

```bash
pip install "heliolinc-gpu[gpu] @ git+https://github.com/eggls6/heliolinc-gpu"   # drop [gpu] for CPU only
heliolinc-gpu simulate demo.csv                    # small synthetic survey with truth
heliolinc-gpu link demo.csv -o linkages.csv        # 180 (r, rdot) hypotheses, ranked by chi2
heliolinc-gpu evaluate demo.csv linkages.csv
```

```python
import heliolinc_gpu as hg
L = hg.HelioLinC(detections)                       # obsId, time, RA, DEC, night, x_obs, y_obs, z_obs
result = L.run(hg.hypothesis_grid())               # DataFrame sorted by chi2_red
```

## Layout

| Path | Contents |
| --- | --- |
| `heliolinc_gpu/` | The package: `linker`, `tracklets`, `geometry`, `propagate`, `cluster`, `stats`, `chi2`, `backend`, `synthetic`, `cli` |
| `tests/` | pytest suite (propagation vs SPICE, DBSCAN vs scikit-learn, end-to-end linking, CLI) |
| `examples/lsst/` | LSST-cadence simulation and evaluation scripts used for validation |
| `docs/`, `mkdocs.yml` | MkDocs Material site, deployed to GitHub Pages by `.github/workflows/docs.yml` |

## Development

```bash
pip install -e ".[test,docs]"
pytest
mkdocs serve
```

The GPU path shares all its code with the CPU path, but it has not yet been run on GPU hardware.
