"""Purity steps: exclusive de-duplication, deep-drilling thinning with re-attachment, cluster splitting."""
import numpy as np
import pandas as pd

import heliolinc3d_gpu as hg
from heliolinc3d_gpu import chi2, purify
from heliolinc3d_gpu.cli import main


def test_exclusive_keeps_best_and_drops_overlaps():
    df = pd.DataFrame(dict(obsIds=[np.array(['a', 'b', 'c', 'd']), np.array(['c', 'e', 'f']), np.array(['g', 'h', 'i'])],
                           n_obs=[4, 3, 3], chi2_red=[0.5, 0.1, 0.2]))
    out = purify.exclusive(df)
    assert sorted(len(o) for o in out.obsIds) == [3, 4]
    assert not any('e' in o for o in out.obsIds)


def _deep_drilling(df, n_rep=20, dt_s=40):
    """Repeat every exposure n_rep times dt_s apart, objects moving linearly in RA/Dec (a dense sequence)."""
    rows = []
    rate = df.groupby('obj')[['RA', 'DEC']].transform(lambda s: 0.0)  # placeholder, motion added below
    for k in range(n_rep):
        d = df.copy()
        dt = k*dt_s/86400
        d['time'] = d.time + dt
        d['RA'] = d.RA + 0.25*dt                  # ~MBA rate, deg/day
        d['obsId'] = d.obsId.astype(str) + f'_{k}'
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_thinning_keeps_survey_and_thins_sequences():
    df = hg.make_synthetic(n_mba=20, n_neo=0, false_per_visit=0, seed=2)
    assert purify.thin_exposures(df).mean() > 0.95
    dd = _deep_drilling(df.head(400))
    m = purify.thin_exposures(dd)
    assert m.mean() < 0.3


def test_reattach_restores_thinned_detections(tmp_path):
    df = hg.make_synthetic(n_mba=25, n_neo=0, false_per_visit=0, seed=4)
    res = hg.HelioLinC(df).run(hg.hypothesis_grid(1.8, 3.6, 10, 0.006, 5))
    res = res[res.chi2_red < 10].reset_index(drop=True)
    # pretend every third detection was thinned away, then re-attach it
    mask = np.arange(len(df)) % 3 != 0
    ids = set(df.obsId.values[mask])
    cut = res.copy()
    cut['obsIds'] = [np.array([i for i in o if i in ids]) for o in res.obsIds]
    cut['n_obs'] = [len(o) for o in cut.obsIds]
    back = purify.reattach(cut, df, mask)
    night = df.set_index('obsId').night
    # removed detections on nights the shortened linkage still covers are the ones that can come back
    expect = sum(sum(night.loc[i] in set(night.loc[list(c)]) for i in o if i not in ids)
                 for o, c in zip(res.obsIds, cut.obsIds))
    assert expect > 0 and back.n_reattached.sum() >= 0.9*expect
    obj = df.set_index('obsId').obj
    assert all(len(set(obj.loc[list(o)])) == 1 for o in back[back.chi2_red < 10].obsIds)


def test_split_recovers_objects_at_large_radius():
    df = hg.make_synthetic(n_mba=60, n_neo=0, false_per_visit=0, seed=7)
    hyps = hg.hypothesis_grid(1.8, 3.6, 8, 0.006, 3)
    found = {}
    for lev in (0, 3):
        res = hg.HelioLinC(df, cr=0.02, split_levels=lev).run(hyps)
        obj = df.set_index('obsId').obj
        found[lev] = {next(iter(s)) for s in (set(obj.loc[list(o)]) for o in res[res.chi2_red < 10].obsIds) if len(s) == 1}
    assert len(found[3]) >= len(found[0])


def test_cli_defaults_exclusive(tmp_path):
    det, out = str(tmp_path/'d.csv'), str(tmp_path/'l.csv')
    main(['simulate', det, '--n-mba', '20', '--n-neo', '0', '--false-per-visit', '20'])
    main(['link', det, '-o', out, '--r-min', '1.8', '--r-max', '3.6', '--n-r', '8', '--rdot-max', '0.006',
          '--n-rdot', '3', '--device', 'cpu'])
    res = pd.read_csv(out)
    ids = [i for s in res.obsIds for i in s.split()]
    assert len(ids) == len(set(ids))
    assert (res.chi2_red < 10).all() and ((res.n_nights > 3) | (res.chi2_red < 2)).all()


def test_reattach_keeps_each_linkage_epoch():
    """Linkages from different rolling windows carry different epochs; the refit must use each one's own
    (0.2.14 used the first row's epoch for all, which mislabelled the refitted states)."""
    from heliolinc3d_gpu.propagate import propagate
    df = hg.make_synthetic(n_mba=25, n_neo=0, false_per_visit=0, seed=4)
    res = hg.HelioLinC(df).run(hg.hypothesis_grid(1.8, 3.6, 10, 0.006, 5))
    res = res[res.chi2_red < 10].reset_index(drop=True)
    mask = np.arange(len(df)) % 3 != 0
    ids = set(df.obsId.values[mask])
    cut = res.copy()
    cut['obsIds'] = [np.array([i for i in o if i in ids]) for o in res.obsIds]
    cut['n_obs'] = [len(o) for o in cut.obsIds]
    base = purify.reattach(cut, df, mask)
    shifted = cut.copy()
    odd = np.arange(len(cut)) % 2 == 1
    st = shifted.loc[odd, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values.astype(float)
    x, v = propagate(np, st[:, :3], st[:, 3:], np.full(odd.sum(), 12.0))
    shifted.loc[odd, ['x', 'y', 'z', 'vx', 'vy', 'vz']] = np.c_[x, v]
    shifted.loc[odd, 'epoch'] = shifted.epoch.values[odd] + 12.0
    back = purify.reattach(shifted, df, mask)
    key = lambda d: {tuple(sorted(o)): r for r, o in zip(d.itertuples(index=False), d.obsIds)}
    kb, kk = key(base), key(back)
    assert set(kb) == set(kk)
    # Compare what the fit determines: the predicted sky positions at the linkage's own detections, each state
    # evaluated at its own epoch. The states themselves are not compared: short arcs (a few nights, dof 2-6)
    # have nearly flat chi^2 valleys, where the converged state moves by up to ~1e-4 au with rounding alone
    # (a 1e-12 relative change of the start does it) while chi^2 changes by < 1e-5, so the CI runner and a
    # laptop disagree at the 1e-6 au level. A wrong epoch label (the 0.2.14 bug) moves the prediction by
    # degrees here; rounding moves it by < 0.1 mas.
    det = df.set_index('obsId')
    for k, rb in kb.items():
        rk = kk[k]
        d = det.loc[list(k)]
        t, o, ci = d.time.values, d[['x_obs', 'y_obs', 'z_obs']].values, np.zeros(len(d), np.int64)
        pb = chi2._predict(np, np.array([[rb.x, rb.y, rb.z, rb.vx, rb.vy, rb.vz]]), ci, t, o, rb.epoch)
        pk = chi2._predict(np, np.array([[rk.x, rk.y, rk.z, rk.vx, rk.vy, rk.vz]]), ci, t, o, rk.epoch)
        assert np.degrees(np.linalg.norm(pb - pk, axis=1).max())*3.6e6 < 1.0      # mas; sigma is 100 mas
        assert abs(rk.chi2_red - rb.chi2_red) < 1e-3*max(rb.chi2_red, 1)
