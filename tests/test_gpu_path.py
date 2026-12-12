"""The GPU code path, run on a strict CuPy stand-in (tests/cupy_shim.py), must give the CPU results."""
import numpy as np
import pandas as pd
import pytest

from heliolinc3d_gpu import HelioLinC, cluster, hypothesis_grid
from heliolinc3d_gpu.backend import Backend
from heliolinc3d_gpu.synthetic import make_synthetic

from cupy_shim import ShimArray, make_backend, shim


def test_shim_is_strict():
    a = shim.arange(5)
    with pytest.raises(TypeError):
        np.asarray(a)
    with pytest.raises(ValueError):
        shim.repeat(a, a)
    with pytest.raises(TypeError):
        a + np.arange(5)
    assert isinstance(a + 1, ShimArray) and int(a.sum()) == 10


def test_dbscan_and_components(monkeypatch):
    B = make_backend(monkeypatch)
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(0, 0.01, (300, 6)), rng.normal(1, 0.01, (100, 6)), rng.uniform(-5, 5, (80, 6))])
    ref = cluster.dbscan(Backend(False), X, 0.05, 3)
    lab = cluster.dbscan(B, shim.asarray(X), 0.05, 3)
    assert (B.host(lab) == ref).all()


@pytest.fixture(scope='module')
def survey():
    return make_synthetic(n_mba=40, n_neo=4, false_per_visit=30, seed=6)


def _key(df):
    return sorted((tuple(sorted(map(int, o))), round(float(c), 6)) for o, c in zip(df.obsIds, df.chi2_red))


def test_linker_on_gpu_path_matches_cpu(monkeypatch, survey):
    hyps = hypothesis_grid(1.0, 3.6, 8, 0.01, 3)
    ref = HelioLinC(survey, backend=Backend(False)).run(hyps)
    B = make_backend(monkeypatch)
    res = HelioLinC(survey, backend=B).run(hyps)
    assert len(res) == len(ref) > 0
    assert _key(res) == _key(ref)


def test_rolling_on_gpu_path(monkeypatch, survey):
    from heliolinc3d_gpu.rolling import rolling
    hyps = hypothesis_grid(1.8, 3.6, 5, 0.006, 3)
    ref = rolling(survey, 4, 2, hyps, backend=Backend(False))
    res = rolling(survey, 4, 2, hyps, backend=make_backend(monkeypatch))
    assert _key(res) == _key(ref)


@pytest.mark.parametrize('extra', [[], ['--window-nights', '4', '--step-nights', '2']])
def test_cli_link_on_gpu_path(monkeypatch, survey, tmp_path, extra):
    """`link --device gpu` end to end through the command line."""
    from heliolinc3d_gpu import cli
    det = tmp_path / 'det.parquet'
    survey.to_parquet(det, index=False)
    args = ['link', str(det), '--r-min', '1.0', '--r-max', '3.6', '--n-r', '8', '--rdot-max', '0.01', '--n-rdot', '3', *extra]
    cli.main(args + ['-o', str(tmp_path / 'cpu.parquet'), '--device', 'cpu'])
    shim_backend = make_backend(monkeypatch)
    monkeypatch.setattr(cli, 'Backend', lambda use_gpu=None: shim_backend)
    cli.main(args + ['-o', str(tmp_path / 'gpu.parquet'), '--device', 'gpu'])
    ref, res = cli.read_result(str(tmp_path / 'cpu.parquet')), cli.read_result(str(tmp_path / 'gpu.parquet'))
    assert len(res) == len(ref) > 0
    assert _key(res) == _key(ref)


def test_reattach_on_gpu_path(monkeypatch, survey):
    from heliolinc3d_gpu import purify
    rng = np.random.default_rng(3)
    mask = rng.random(len(survey)) < 0.85
    hyps = hypothesis_grid(1.8, 3.6, 5, 0.006, 3)
    df = HelioLinC(survey, backend=Backend(False)).run(hyps)
    df = df[df.chi2_red < 10].reset_index(drop=True)
    keep = set(survey.obsId.values[mask].tolist())            # pretend the rest were thinned before linking
    df['obsIds'] = [np.array([o for o in ids if o in keep]) for ids in df.obsIds]
    df['n_obs'] = [len(o) for o in df.obsIds]
    ref = purify.reattach(df, survey, mask, 1.0, backend=Backend(False))
    res = purify.reattach(df, survey, mask, 1.0, backend=make_backend(monkeypatch))
    assert ref.n_obs.sum() > df.n_obs.sum()                 # something was re-attached
    assert _key(res) == _key(ref)
