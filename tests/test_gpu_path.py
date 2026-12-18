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
    for bad in (3, np.int64(3), 2.5):              # CuPy 13: v must be a device array
        with pytest.raises(NotImplementedError):
            shim.searchsorted(a, bad)
    assert int(shim.searchsorted(a, shim.asarray([3]))[0]) == 3
    for f in (lambda: shim.where(True, a, 0), lambda: shim.sum(3)):
        with pytest.raises(NotImplementedError):
            f()
    e = shim.zeros(0, dtype=shim.int64)
    for f in (lambda: shim.bincount(e, minlength=3), lambda: e.max(), lambda: shim.median(e)):
        with pytest.raises(ValueError):
            f()


@pytest.mark.parametrize('n', [0, 1, 2, 5])
def test_empty_and_isolated_points(monkeypatch, n):
    """No neighbour pairs at all (the crash in cupy.bincount on real hardware)."""
    from heliolinc3d_gpu import chi2, stats
    B = make_backend(monkeypatch)
    X = np.arange(n*6, dtype=float).reshape(n, 6)*10            # far apart: no pairs
    assert (B.host(cluster.dbscan(B, shim.asarray(X), 0.05, 3)) == -1).all()
    assert (B.host(cluster.dbscan(B, shim.asarray(X), 0.05, 1)) == np.arange(n)).all()
    i = shim.zeros(0, dtype=shim.int64)
    assert B.host(cluster.edge_components(shim, n, i, i)).tolist() == list(range(n))
    m, v, c = stats.trimmed_mean_var(shim, shim.zeros((0, 6)), i, 0)
    assert m.shape == (0, 6) and c.shape == (0,)
    S, c2, dof = chi2.refine(shim, shim.zeros((0, 6)), i, shim.zeros((0, 3)), shim.zeros(0), shim.zeros((0, 3)),
                             shim.zeros(0), 0.0)
    assert S.shape == (0, 6)


def test_dbscan_and_components(monkeypatch):
    B = make_backend(monkeypatch)
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(0, 0.01, (300, 6)), rng.normal(1, 0.01, (100, 6)), rng.uniform(-5, 5, (80, 6))])
    ref = cluster.dbscan(Backend(False), X, 0.05, 3)
    lab = cluster.dbscan(B, shim.asarray(X), 0.05, 3)
    assert (B.host(lab) == ref).all()


@pytest.mark.parametrize('chunk', [1, 7, 50, 2_000_000])
def test_neighbour_pairs_chunked(monkeypatch, chunk):
    """Small chunks force the chunk-boundary search (CuPy 13 searchsorted with scalar v crashed here)."""
    make_backend(monkeypatch)
    rng = np.random.default_rng(3)
    X = np.concatenate([rng.normal(0, 0.02, (150, 6)), rng.uniform(-1, 1, (100, 6))])
    ri, rj = cluster.neighbour_pairs(np, X, 0.05)
    ref = sorted(zip(ri.tolist(), rj.tolist()))
    assert len(ref) > 100
    i, j = cluster.neighbour_pairs(shim, shim.asarray(X), 0.05, chunk=chunk)
    assert sorted(zip(i.get().tolist(), j.get().tolist())) == ref
    ci, cj = cluster.neighbour_pairs(np, X, 0.05, chunk=chunk)
    assert sorted(zip(ci.tolist(), cj.tolist())) == ref


def test_dbscan_small_chunks_gpu_path(monkeypatch):
    B = make_backend(monkeypatch)
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.normal(0, 0.01, (200, 6)), rng.uniform(-5, 5, (50, 6))])
    ref = cluster.dbscan(Backend(False), X, 0.05, 3)
    real = cluster.neighbour_pairs
    monkeypatch.setattr(cluster, 'neighbour_pairs', lambda xp, X, eps, **kw: real(xp, X, eps, chunk=97))
    assert (B.host(cluster.dbscan(B, shim.asarray(X), 0.05, 3)) == ref).all()


@pytest.fixture(scope='module')
def survey():
    return make_synthetic(n_mba=40, n_neo=4, false_per_visit=30, seed=6)


def _key(df):
    if not len(df):
        return []
    return sorted((tuple(sorted(map(int, o))), round(float(c), 6)) for o, c in zip(df.obsIds, df.chi2_red))


def test_linker_on_gpu_path_matches_cpu(monkeypatch, survey):
    hyps = hypothesis_grid(1.0, 3.6, 8, 0.01, 3)
    ref = HelioLinC(survey, backend=Backend(False)).run(hyps)
    B = make_backend(monkeypatch)
    res = HelioLinC(survey, backend=B).run(hyps)
    assert len(res) == len(ref) > 0
    assert _key(res) == _key(ref)


def test_rho_min_on_gpu_path(monkeypatch, survey):
    hyps = hypothesis_grid(0.9, 1.1, 3, 0.02, 3)
    ref = HelioLinC(survey, backend=Backend(False), rho_min=0.05, batch_pairs=50).run(hyps)
    res = HelioLinC(survey, backend=make_backend(monkeypatch), rho_min=0.05, batch_pairs=50).run(hyps)
    assert _key(res) == _key(ref)


def test_batched_pairs_on_gpu_path(monkeypatch, survey):
    hyps = hypothesis_grid(1.0, 3.6, 6, 0.01, 3)
    ref = HelioLinC(survey, backend=Backend(False), batch_pairs=0).run(hyps)
    L = HelioLinC(survey, backend=make_backend(monkeypatch), batch_pairs=50)
    assert L.nbatches > 2
    assert _key(L.run(hyps)) == _key(ref)


def test_rolling_on_gpu_path(monkeypatch, survey):
    from heliolinc3d_gpu.rolling import rolling
    hyps = hypothesis_grid(1.8, 3.6, 5, 0.006, 3)
    ref = rolling(survey, 4, 2, hyps, backend=Backend(False))
    res = rolling(survey, 4, 2, hyps, backend=make_backend(monkeypatch))
    assert _key(res) == _key(ref)


@pytest.mark.parametrize('extra', [[], ['--window-nights', '4', '--step-nights', '2'], ['--rho-min', '0.02']])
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


def test_empty_hypotheses_and_windows(monkeypatch, survey):
    """Hypotheses without arrows or clusters, and rolling windows without detections."""
    from heliolinc3d_gpu.rolling import rolling
    B = make_backend(monkeypatch)
    L = HelioLinC(survey, backend=B)
    assert L.link_hypothesis(60.0, 0.0) == []                  # beyond every object: few or no arrows
    assert L.link_hypothesis(2.5, 0.0) is not None
    n0 = survey.night.min()
    gap = survey[(survey.night < n0 + 2) | (survey.night > n0 + 3)]   # windows inside the gap are empty
    hyps = hypothesis_grid(1.8, 3.6, 3, 0.006, 3)
    ref = rolling(gap, 2, 1, hyps, backend=Backend(False), min_nights=2, min_samples=2)
    res = rolling(gap, 2, 1, hyps, backend=B, min_nights=2, min_samples=2)
    assert len(ref) > 0 and _key(res) == _key(ref)


@pytest.mark.parametrize('budget', ['large', 'tiny'])
def test_rate_index_and_device_arrows_on_gpu_path(monkeypatch, survey, budget):
    """Rate index plus arrows kept on the device (or spilled to the host at once with a tiny budget) on the
    strict CuPy stand-in: the same linkages as the CPU without batches."""
    import heliolinc3d_gpu.linker as lk
    monkeypatch.setattr(lk, 'RATE_BLOCK', 8)
    hyps = hypothesis_grid(1.0, 3.6, 6, 0.01, 3)
    ref = HelioLinC(survey, backend=Backend(False), batch_pairs=0).run(hyps)
    B = make_backend(monkeypatch)
    if budget == 'tiny':
        monkeypatch.setattr(lk, 'ARROW_PART_BYTES', 10**12)
    L = HelioLinC(survey, backend=B, batch_pairs=50, rate_index=True)
    assert L.nbatches > 2
    assert _key(L.run(hyps)) == _key(ref)
    assert L._ri is not None and L.stats['streamed'] > 0


@pytest.mark.parametrize('radial', ['sundman', 'rk4'])
def test_radial_methods_on_gpu_path(monkeypatch, survey, radial):
    """Both radial solutions run on the strict CuPy stand-in and match the CPU."""
    hyps = hypothesis_grid(1.0, 3.6, 4, 0.01, 3)
    ref = HelioLinC(survey, backend=Backend(False), radial=radial).run(hyps)
    B = make_backend(monkeypatch)
    assert _key(HelioLinC(survey, backend=B, radial=radial).run(hyps)) == _key(ref)
