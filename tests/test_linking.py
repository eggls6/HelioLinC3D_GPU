"""End-to-end linking on synthetic surveys: one station, two stations, and the command line."""
import numpy as np
import pandas as pd

import heliolinc3d_gpu as hg
from heliolinc3d_gpu.cli import main


def _found(df, res, cut=10):
    obj = df.set_index('obsId').obj
    good = set()
    for ids, c in zip(res.obsIds, res.chi2_red):
        s = set(obj.loc[list(ids)])
        if c < cut and len(s) == 1 and 'FD' not in s:
            good |= s
    return good


def test_single_station():
    df = hg.make_synthetic(n_mba=40, n_neo=6, false_per_visit=50, seed=5)
    res = hg.HelioLinC(df).run(hg.hypothesis_grid(1.0, 3.6, 12, 0.02, 7))
    good = _found(df, res)
    assert len(good) >= 0.9*46
    assert res.chi2_red.is_monotonic_increasing


def test_two_stations_link_across():
    df = hg.make_synthetic(n_mba=30, n_neo=0, false_per_visit=0, stations=2, seed=3)
    res = hg.HelioLinC(df).run(hg.hypothesis_grid(1.8, 3.6, 10, 0.006, 5))
    st = df.set_index('obsId').station
    both = [len(set(st.loc[list(i)])) == 2 for i in res.obsIds]
    assert len(_found(df, res[both], cut=3)) >= 27


def test_cli_round_trip(tmp_path, capsys):
    det, out = str(tmp_path/'d.csv'), str(tmp_path/'l.csv')
    main(['simulate', det, '--n-mba', '20', '--n-neo', '0', '--false-per-visit', '20'])
    main(['link', det, '-o', out, '--r-min', '1.8', '--r-max', '3.6', '--n-r', '8', '--rdot-max', '0.006',
          '--n-rdot', '3', '--device', 'cpu'])
    res = pd.read_csv(out)
    assert len(res) > 0 and {'obsIds', 'chi2_red', 'x', 'vx', 'epoch'} <= set(res.columns)
    main(['evaluate', det, out])
    assert 'MBA' in capsys.readouterr().out
