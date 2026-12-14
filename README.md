<p align="center"><img src="docs/assets/logo.svg" width="140" alt="HelioLinC3D_GPU logo"></p>

# HelioLinC3D_GPU

GPU-ready HelioLinC linking of asteroid detections with heliocentric (r, ṙ) hypotheses. It runs on
NumPy/SciPy, or on CuPy when a CUDA GPU is present. Light-time correction, self-consistent radial motion,
mean-state filtering, χ² ranking and multi-station support are built in.

**Documentation:** https://eggls6.github.io/HelioLinC3D_GPU/

```bash
pip install "heliolinc3d-gpu[gpu] @ git+https://github.com/eggls6/HelioLinC3D_GPU"   # drop [gpu] for CPU only
heliolinc3d-gpu simulate demo.csv                    # small synthetic survey with truth
heliolinc3d-gpu link demo.csv -o linkages.csv        # 180 (r, rdot) hypotheses, ranked by chi2
heliolinc3d-gpu evaluate demo.csv linkages.csv
heliolinc3d-gpu ppdb diasources.csv -o det.parquet --truth ssobjects.csv   # Rubin PPDB -> linker input ([ppdb])
heliolinc3d-gpu difi det.parquet linkages.csv          # findable objects, completeness, purity (difi-style)
heliolinc3d-gpu ades det.parquet linkages.csv --submitter "A. Astronomer" --institution "..."  # SARC check + ADES
heliolinc3d-gpu link season.csv --window-nights 14 --step-nights 1   # rolling windows for long data sets
heliolinc3d-gpu pipeline "ppdb/*.parquet" -o run1     # PPDB -> link -> find_orb -> known.csv / new.csv
```

```python
import heliolinc3d_gpu as hg
L = hg.HelioLinC(detections)                       # obsId, time, RA, DEC, night, x_obs, y_obs, z_obs
result = L.run(hg.hypothesis_grid())               # DataFrame sorted by chi2_red
```

## Layout

| Path | Contents |
| --- | --- |
| `heliolinc3d_gpu/` | The package: `linker`, `tracklets`, `geometry`, `propagate`, `cluster`, `stats`, `chi2`, `backend`, `synthetic`, `rolling`, `ppdb`, `findability`, `sarc`, `ades`, `identify`, `submit`, `orbits`, `findorb`, `pipeline`, `cli` |
| `tests/` | pytest suite (propagation vs SPICE, DBSCAN vs scikit-learn, end-to-end linking, CLI) |
| `examples/animation/` | Simulates and links the LSST field shown in the docs animation |
| `examples/lsst/` | LSST-cadence simulation and evaluation scripts used for validation |
| `docs/`, `mkdocs.yml` | MkDocs Material site, deployed to GitHub Pages by `.github/workflows/docs.yml` |

## Development

```bash
pip install -e ".[test,docs]"
pytest
mkdocs serve
```

The GPU path shares all its code with the CPU path, but it has not yet been run on GPU hardware.
