"""Run the new linker on an LSST-cadence simulation; CPU: hypotheses spread over worker processes."""
import sys, time, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import heliolinc3d_gpu as hg
path, out = sys.argv[1], sys.argv[2]; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
kw = dict(cr=float(sys.argv[4]) if len(sys.argv) > 4 else 0.002)
for a in sys.argv[5:]:
    k, v = a.split('='); kw[k] = eval(v)
L = None
def init():
    global L
    L = hg.HelioLinC(pd.read_csv(path, low_memory=False), **kw)
def work(h):
    with np.errstate(all='ignore'):
        r = L.link_hypothesis(*h)
    return r, L.stats.get('skipped', 0), 0
if __name__ == '__main__':
    hyps = hg.hypothesis_grid()
    t0 = time.time()
    with Pool(nw, initializer=init) as pool:
        res = pool.map(work, hyps, chunksize=2)
    t_hyp = time.time() - t0
    init()
    cl = hg.HelioLinC.merge([r[0] for r in res]); print('skipped (degenerate) hypothesis-roots, cumulative per worker:', [r[1] for r in res][-4:])
    t1 = time.time(); df = L.finalize(cl); t_chi = time.time() - t1
    df.to_pickle(out)
    print(f'{path} kw={kw}: tracklets {L.ntracklets} ({L.t_tracklets:.1f}s), hypotheses {len(hyps)} in {t_hyp:.0f}s wall on {nw} procs, candidates {len(df)}, chi2 refine {t_chi:.0f}s')
