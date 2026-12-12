# Installation

HelioLinC3D_GPU needs Python 3.10 or newer, NumPy, SciPy and pandas. The GPU path also needs
[CuPy](https://cupy.dev) and a CUDA device.

=== "CPU"

    ```bash
    pip install "heliolinc3d-gpu @ git+https://github.com/eggls6/HelioLinC3D_GPU"
    ```

=== "GPU (CUDA 12)"

    ```bash
    pip install "heliolinc3d-gpu[gpu] @ git+https://github.com/eggls6/HelioLinC3D_GPU"
    ```

    The `gpu` extra installs `cupy-cuda12x`. For other CUDA versions, install the matching CuPy wheel
    yourself, for example `pip install cupy-cuda11x`. See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).
    RAPIDS `pylibcugraph` is not needed: without it, connected components use a built-in GPU routine.

=== "Development"

    ```bash
    git clone https://github.com/eggls6/HelioLinC3D_GPU
    cd HelioLinC3D_GPU
    pip install -e ".[test,docs]"
    pytest
    mkdocs serve        # docs at http://127.0.0.1:8000
    ```

## Check the installation

```bash
heliolinc3d-gpu --version
python -c "import heliolinc3d_gpu as hg; print(hg.Backend())"
```

`Backend()` prints `Backend(cupy/GPU)` when CuPy finds a CUDA device. Otherwise it prints
`Backend(numpy/CPU)`. Nothing else changes: the same code runs on both.

## Optional packages

| Package | Used for |
| --- | --- |
| `cupy-cuda12x` | GPU backend |
| `pyarrow` | reading and writing `.parquet` |
| `scikit-learn`, `spiceypy` | reference checks in the test suite |
| `astropy` | observer positions for real data (see [input data](../data/input.md)) |
