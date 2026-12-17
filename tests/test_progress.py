"""Progress display: bar and log styles, the ETA, and progress from the linker, rolling windows and the CLI."""
import io

import numpy as np
import pytest

from heliolinc3d_gpu import HelioLinC, hypothesis_grid
from heliolinc3d_gpu.progress import Progress, fmt_time, resolve_mode
from heliolinc3d_gpu.rolling import rolling
from heliolinc3d_gpu.synthetic import make_synthetic


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(scope='module')
def survey():
    return make_synthetic(n_mba=30, n_neo=3, false_per_visit=20, seed=8)


def test_fmt_and_modes():
    assert fmt_time(5) == '00:05' and fmt_time(3725) == '1:02:05' and fmt_time(None) == '?'
    assert resolve_mode(None) == 'off' and resolve_mode('auto', io.StringIO()) == 'log'
    with pytest.raises(ValueError):
        resolve_mode('loud')


def test_log_mode_eta(monkeypatch):
    clock = Clock()
    monkeypatch.setattr('heliolinc3d_gpu.progress.time.time', clock)
    f = io.StringIO()
    p = Progress(100, 'work', 'log', file=f, interval=10, unit='items')
    clock.t += 20
    p.update(25, 'a')                     # 25 % in 20 s -> 60 s left
    clock.t += 1
    p.update(30)                          # within the interval: no line
    p.close()
    lines = f.getvalue().splitlines()
    assert lines[0] == 'work: started, 100 items'
    assert lines[1] == 'work: 25/100 items (25%), elapsed 00:20, ETA 01:00 | a'
    assert lines[2].startswith('work: 100/100 items (100%), elapsed 00:21') and len(lines) == 3


def test_bar_mode_and_off():
    f = io.StringIO()
    with Progress(4, 'hyp', 'bar', file=f) as p:
        for k in range(4):
            p.update(k + 1, f'{k} clusters', force=True)
    s = f.getvalue()
    assert s.count('\r') >= 4 and s.endswith('\n') and '100%|' in s and '4/4' in s
    f = io.StringIO()
    with Progress(4, 'hyp', 'off', file=f) as p:
        p.update(2)
    assert f.getvalue() == ''


def test_linker_and_rolling_progress(survey, capsys):
    hyps = hypothesis_grid(1.5, 3.5, 3, 0.01, 3)
    ref = HelioLinC(survey).run(hyps)
    res = HelioLinC(survey).run(hyps, progress='log', progress_interval=0)
    err = capsys.readouterr().err
    assert 'hypotheses: 9/9 hypotheses (100%)' in err and 'chi2 fit (' in err and 'still improving' in err
    assert len(res) == len(ref) and np.allclose(res.chi2_red, ref.chi2_red)
    rolling(survey, 5, 2, hyps, progress='log', progress_interval=0)
    err = capsys.readouterr().err
    assert 'windows: started' in err and 'hyp 9/9' in err and 'chi2 fit of' in err and '(100%)' in err


def test_chi2_callback(survey):
    calls = []
    L = HelioLinC(survey)
    cl = HelioLinC.merge([L.link_hypothesis(2.5, 0.0)])
    L.finalize(cl, 20, callback=lambda i, n, a: calls.append((i, n, a)))
    assert calls and calls[-1][0] <= 20 and all(n == 20 for _, n, _ in calls)
    assert [c[0] for c in calls] == sorted(c[0] for c in calls)


def test_cli_progress(survey, tmp_path, capsys):
    from heliolinc3d_gpu.cli import main
    p = tmp_path / 'det.csv'
    survey.to_csv(p, index=False)
    main(['link', str(p), '-o', str(tmp_path / 'a.csv'), '--n-r', '3', '--n-rdot', '3', '--progress', 'log',
          '--progress-interval', '0'])
    err = capsys.readouterr().err
    assert 'hypotheses: 9/9' in err and 'chi2 fit' in err
    main(['link', str(p), '-o', str(tmp_path / 'b.csv'), '--n-r', '3', '--n-rdot', '3', '--progress', 'off'])
    assert capsys.readouterr().err == ''


def test_worker_pool_reports_running_windows(capsys, monkeypatch):
    """Windows on a process pool (as with several GPUs) report their hypotheses, so the ETA moves inside windows."""
    import heliolinc3d_gpu as hg
    import importlib
    ro = importlib.import_module('heliolinc3d_gpu.rolling')       # the package exports the function rolling
    monkeypatch.setattr(ro, '_POLL', 0.05)
    df = hg.make_synthetic(n_mba=20, n_neo=0, nights=(0, 1, 3, 5, 7, 9, 11, 13), false_per_visit=20, seed=4)
    df['night'] = np.floor(df.time - df.time.min() + 0.5).astype(int)
    hyps = hg.hypothesis_grid(1.8, 3.6, 6, 0.006, 3)
    ref = hg.rolling(df, 10, 4, hyps, merge='none', workers=1)
    res = hg.rolling(df, 10, 4, hyps, merge='none', workers=2, hyp_split=1, progress='log', progress_interval=0)
    err = capsys.readouterr().err
    assert 'running nights' in err and 'hyp ' in err
    assert len(res) == len(ref)
