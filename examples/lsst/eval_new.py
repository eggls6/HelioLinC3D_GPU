"""Evaluate new-linker output against truth: recovery, impure clusters, effect of chi2 ranking."""
import sys, numpy as np, pandas as pd
path, res_path = sys.argv[1], sys.argv[2]
df = pd.read_csv(path, low_memory=False); obj = df.obj.values; night = df.night.values
oid2i = pd.Series(np.arange(len(df)), index=df.obsId.values)
kind = np.where(pd.Series(obj).str.match(r'^(S1|M[0-9])'), 'MBA', np.where(pd.Series(obj).str.match(r'^N[0-9]'), 'NEO', 'false'))
p = np.load(path + '.tracklets.npy') if len(sys.argv) < 4 else None
import common as c  # examples/lsst/common.py
if p is None:
    p = c.make_tracklets(df)
same = obj[p[:, 0]] == obj[p[:, 1]]
tp = pd.DataFrame({'obj': obj[p[same, 0]], 'night': night[p[same, 0]], 'k': kind[p[same, 0]]}); tp = tp[tp.k != 'false']
fn = tp.groupby('obj').night.nunique(); fn = set(fn[fn >= 3].index)
k_of = dict(zip(obj, kind))
nf = {k: sum(1 for o in fn if k_of[o] == k) for k in ['MBA', 'NEO']}
info = pd.read_csv(path.replace('.csv', '_neo_info.csv')).set_index('obj')
nnear = sum(1 for o in fn if k_of[o] == 'NEO' and info.loc[o, 'rho_tref'] < 0.5)
R = pd.read_pickle(res_path)
idx = [oid2i[np.asarray(o)].values for o in R.obsIds]
R['pure'] = [len(set(obj[i])) == 1 and kind[i[0]] != 'false' for i in idx]
R['who'] = [obj[i[0]] for i in idx]
rows = []
for cut in [np.inf, 100, 10, 3]:
    S = R[R.chi2_red < cut]
    po = set(S.who[S.pure])
    rows.append(dict(chi2_red_cut=cut, MBA=f"{sum(1 for o in po if k_of[o]=='MBA' and o in fn)}/{nf['MBA']}",
                     NEO=f"{sum(1 for o in po if k_of[o]=='NEO' and o in fn)}/{nf['NEO']}",
                     NEO_rho_lt_0p5=f"{sum(1 for o in po if k_of[o]=='NEO' and o in fn and info.loc[o,'rho_tref']<0.5)}/{nnear}",
                     clusters=len(S), impure=int((~S.pure).sum()), purity=round(S.pure.mean(), 3) if len(S) else 1))
print(pd.DataFrame(rows).to_string(index=False))
