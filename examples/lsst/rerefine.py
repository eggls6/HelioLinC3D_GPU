"""Warm-start chi2 refinement of a stored result (adds iterations); writes <pkl>.r30.pkl"""
import sys, numpy as np, pandas as pd, time
from heliolinc3d_gpu import chi2 as cm, geometry as ge
path, rp = sys.argv[1], sys.argv[2]
df = pd.read_csv(path, low_memory=False); R = pd.read_pickle(rp)
oid2i = pd.Series(np.arange(len(df)), index=df.obsId.values)
idx = [oid2i[np.asarray(o)].values for o in R.obsIds]
u = ge.radec_to_ecliptic_unit(np, df.RA.values, df.DEC.values); o = df[['x_obs','y_obs','z_obs']].values; t = df.time.values
sig = np.radians(df.sigma_arcsec.values/3600)
ci = np.concatenate([np.full(len(i), k) for k, i in enumerate(idx)]); mem = np.concatenate(idx)
t0 = time.time()
with np.errstate(all='ignore'):
    S, chi, dof = cm.refine(np, R[['x','y','z','vx','vy','vz']].values, ci, u[mem], t[mem], o[mem], sig[mem], R.epoch.iloc[0], iters=30, lam0=1e-6)
R[['x','y','z','vx','vy','vz']] = S; R['chi2'] = chi; R['chi2_red'] = chi/np.maximum(dof, 1)
R.sort_values('chi2_red').reset_index(drop=True).to_pickle(rp.replace('.pkl', '.r30.pkl'))
print('re-refined', len(R), 'clusters in', round(time.time()-t0), 's')
