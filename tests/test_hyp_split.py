"""Rolling windows with the hypotheses of every window split over CPU processes give the same linkages."""
import numpy as np

import heliolinc3d_gpu as hg
from heliolinc3d_gpu.rolling import hypothesis_chunks

NIGHTS = (0, 1, 3, 5, 7, 9, 11, 13)
HYPS = hg.hypothesis_grid(1.8, 3.6, 6, 0.006, 3)


def test_hypothesis_chunks():
    assert hypothesis_chunks(40, 1, 180, 8) == 1             # enough windows: whole windows
    assert hypothesis_chunks(2, 1, 180, 100) == 180          # capped at the number of hypotheses
    assert hypothesis_chunks(3, 1, 180, 16) == 22            # ceil(64 / 3)
    assert hypothesis_chunks(3, 1, 180, 16, split=1) == 1
    assert hypothesis_chunks(3, 1, 180, 16, split=5) == 5


def test_split_matches_unsplit():
    df = hg.make_synthetic(n_mba=15, n_neo=0, nights=NIGHTS, false_per_visit=10, seed=5)
    df['night'] = np.floor(df.time - df.time.min() + 0.5).astype(int)
    kw = {'window_nights': 10, 'step_nights': 4, 'hypotheses': HYPS, 'merge': 'none', 'chi2_max': 10.0}
    ref = hg.rolling(df, workers=1, **kw)
    split = hg.rolling(df, workers=2, hyp_split=4, **kw)
    whole = hg.rolling(df, workers=2, hyp_split=1, **kw)
    assert len(ref) > 5

    def key(r):
        return sorted((int(w), tuple(sorted(o.tolist())), round(float(c), 6))
                      for w, o, c in zip(r.window_start, r.obsIds, r.chi2_red))
    assert key(split) == key(ref) == key(whole)
