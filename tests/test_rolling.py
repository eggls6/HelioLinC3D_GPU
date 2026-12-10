"""Rolling linking windows over a longer synthetic survey."""
import numpy as np
import pandas as pd

import heliolinc3d_gpu as hg
from heliolinc3d_gpu.cli import main, read_result

NIGHTS = (0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19)
HYPS = hg.hypothesis_grid(1.8, 3.6, 10, 0.006, 5)


def _survey():
    df = hg.make_synthetic(n_mba=30, n_neo=0, nights=NIGHTS, false_per_visit=20, seed=11)
    df['night'] = np.floor(df.time - df.time.min() + 0.5).astype(int)      # calendar nights
    return df


def test_window_starts_cover_all_nights():
    s = hg.window_starts(np.arange(0, 30), 14, 5)
    assert s[0] == 0 and s[-1] + 13 == 29 and np.all(np.diff(s) > 0)
    assert hg.window_starts(np.arange(5, 10), 14, 1) == [5]


def test_rolling_union_gives_one_arc_per_object():
    df = _survey()
    obj = df.set_index('obsId').obj
    for merge in ('none', 'exact', 'subset', 'union'):
        res = hg.rolling(df, window_nights=10, step_nights=3, hypotheses=HYPS, merge=merge)
        good = res[res.chi2_red < 10]
        who = [set(obj.loc[list(i)]) for i in good.obsIds]
        assert all(len(w) == 1 and 'FD' not in w for w in who)
        found = {next(iter(w)) for w in who}
        assert len(found) >= 27
        if merge == 'union':
            assert len(good) <= 1.2*len(found)                # about one linkage per object
            assert good.n_nights.max() > 6                    # arcs longer than one window
            assert (good.n_merged > 1).any()


def test_cli_rolling(tmp_path):
    det, out = str(tmp_path/'d.csv'), str(tmp_path/'l.pkl')
    _survey().to_csv(det, index=False)
    main(['link', det, '-o', out, '--window-nights', '10', '--step-nights', '5', '--r-min', '1.8', '--r-max', '3.6',
          '--n-r', '8', '--rdot-max', '0.006', '--n-rdot', '3', '--device', 'cpu', '--chi2-max', '10'])
    res = read_result(out)
    assert len(res) > 0 and {'window_start', 'window_end', 'n_windows', 'n_merged'} <= set(res.columns)
