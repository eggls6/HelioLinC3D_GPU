"""Hand linkages to orbit fitters: find_orb, GRSS and layup.

The linker's χ² fit gives each linkage a two-body state (`x`..`vz`, heliocentric ecliptic J2000, au and au/day,
at `epoch` in MJD TDB, GM = k^2). These are starting orbits from short arcs, not final orbits. This module writes
the observations in the format each fitter reads, together with the state as its initial guess:

| fitter | observations | initial orbit |
| --- | --- | --- |
| [find_orb](https://www.projectpluto.com/find_orb.htm) (`fo`) | `obs/<trkSub>.psv` (ADES PSV, one file per linkage) | one `fo obs/<trkSub>.psv -v JD<epoch>,x,y,z,vx,vy,vz,TDB` run per linkage in `run_find_orb.sh` (heliocentric ecliptic J2000 is fo's default for `-v`) |
| [GRSS](https://github.com/rahil-makadia/grss) | one ADES XML file per linkage, `<trkSub>.xml` (GRSS reads XML; `provID` holds the trkSub) | `initial_orbits.json`: GRSS cometary dicts `{t, e, q, tp, om, w, i}` (heliocentric ecliptic, angles in radians, t and tp in MJD TDB), and `fit_grss.py` |
| [layup](https://github.com/Smithsonian/layup) | `obs.psv` (ADES PSV, run with `-pid trkSub`) | `guess.psv`: layup orbit rows, FORMAT CART (heliocentric ecliptic), `epochMJD_TDB`, `flag` 0 |

All three take the observations as ADES, written by `ades.ades_rows` (catalogue values, UTC times).
"""
import json
import os

import numpy as np
import pandas as pd

from . import __version__, ades
from .constants import GM

STATE = ['x', 'y', 'z', 'vx', 'vy', 'vz']


def elements(L, mu=GM):
    """Heliocentric ecliptic osculating elements of the linkages' states.

    Returns a DataFrame with `a` [au] (negative if hyperbolic), `e`, `q` [au], `i`, `node`, `peri`, `M` [deg]
    (M is the hyperbolic mean anomaly for e > 1), `tp` (perihelion time, MJD TDB) and `epoch` (MJD TDB).
    """
    r = L[STATE[:3]].to_numpy(float)
    v = L[STATE[3:]].to_numpy(float)
    ep = L.epoch.to_numpy(float)
    R = np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    H = np.linalg.norm(h, axis=1)
    ev = np.cross(v, h) / mu - r / R[:, None]
    e = np.linalg.norm(ev, axis=1)
    a = 1.0 / (2.0 / R - (v ** 2).sum(1) / mu)
    q = H ** 2 / mu / (1.0 + e)
    n = np.cross(np.array([0.0, 0.0, 1.0]), h)
    N = np.linalg.norm(n, axis=1)
    inc = np.degrees(np.arccos(np.clip(h[:, 2] / H, -1, 1)))
    node = np.where(N > 0, np.degrees(np.arctan2(n[:, 1], n[:, 0])), 0.0) % 360.0
    # argument of perihelion and true anomaly, measured in the orbit plane
    hx = h / H[:, None]
    nref = np.where((N > 0)[:, None], n / np.where(N > 0, N, 1.0)[:, None], np.array([1.0, 0.0, 0.0]))
    peri = np.degrees(np.arctan2((np.cross(nref, ev) * hx).sum(1), (nref * ev).sum(1))) % 360.0
    nu = np.arctan2((np.cross(ev, r) * hx).sum(1), (ev * r).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        ell = e < 1.0
        E = 2.0 * np.arctan(np.sqrt(np.abs((1 - e) / (1 + e))) * np.tan(nu / 2))
        M_ell = E - e * np.sin(E)
        F = 2.0 * np.arctanh(np.sqrt(np.abs((e - 1) / (e + 1))) * np.tan(nu / 2))
        M_hyp = e * np.sinh(F) - F
        M = np.where(ell, M_ell, M_hyp)
        nmot = np.sqrt(mu / np.abs(a) ** 3)
        tp = ep - M / nmot
    Mdeg = np.where(ell, np.degrees(M) % 360.0, np.degrees(M))
    return pd.DataFrame({'a': a, 'e': e, 'q': q, 'i': inc, 'node': node, 'peri': peri, 'M': Mdeg, 'tp': tp,
                         'epoch': ep}, index=L.index)


def _rows(det, L, ids_column, prefix, start):
    rows = ades.ades_rows(det, L, ids_column, prefix, start)
    names = [ades.trksub(prefix, start + k) for k in range(len(L))]
    return rows, names


def write_find_orb(outdir, det, L, ids_column='obsIds', prefix='HL', start=0, submitter='HelioLinC3D_GPU user',
                   institution='unknown', fo='fo'):
    """`obs/<trkSub>.psv` (ADES PSV, one file per linkage) and `run_find_orb.sh` (one `fo` call per linkage, with
    its state as initial orbit). One file per object, because `fo` loaded no observations for most objects of a
    large combined file (90,000 rows) when one was selected with `-P`."""
    os.makedirs(os.path.join(outdir, 'obs'), exist_ok=True)
    rows, names = _rows(det, L, ids_column, prefix, start)
    head = ades.header(submitter, institution)
    for name in names:
        with open(os.path.join(outdir, 'obs', f'{name}.psv'), 'w') as f:
            f.write('\n'.join(head + ades.to_psv(rows[rows.trkSub == name])) + '\n')
    lines = ['#!/bin/sh', f'# find_orb runs for {len(L)} linkages, written by HelioLinC3D_GPU v{__version__}.',
             '# Each run fits one trkSub from the linker state (-v: JD TDB epoch, heliocentric ecliptic',
             '# J2000 position [au] and velocity [au/day]). Results go to OUT/<trkSub>/.',
             '# Usage: sh run_find_orb.sh [OUT] [trkSub ...]   (FO=/path/to/fo to choose the binary)',
             'OUT=${1:-find_orb_out}', '[ $# -gt 0 ] && shift', f'FO=${{FO:-{fo}}}', 'cd "$(dirname "$0")"',
             'run() { [ $SEL -eq 1 ] && ! echo " $WANT " | grep -q " $1 " && return 0',
             '        mkdir -p "$OUT/$1" && "$FO" "obs/$1.psv" -O "$OUT/$1" "-v$2" > "$OUT/$1/fo.log" 2>&1',
             '        echo "$1: $(grep -a "a=" "$OUT/$1/fo.log" | tail -1)"; }',
             'WANT="$*"; SEL=0; [ -n "$WANT" ] && SEL=1']
    for name, (_, s) in zip(names, L.iterrows()):
        vec = (f'JD{s.epoch + 2400000.5:.8f},{s.x:.13f},{s.y:.13f},{s.z:.13f},'
               f'{s.vx:.15f},{s.vy:.15f},{s.vz:.15f},TDB')
        lines.append(f'run {name} "{vec}"')
    p = os.path.join(outdir, 'run_find_orb.sh')
    with open(p, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.chmod(p, 0o755)
    return names


def _xml_escape(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


def ades_xml(rows, provid):
    """Minimal ADES XML (version 2022) with one `<optical>` element per row, flat under the root, as GRSS reads it
    (`pandas.read_xml`). `provid` goes into `provID`."""
    cols = [c for c in rows.columns if c not in ('trkSub', 'permID', 'provID')]
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<ades version="2022">']
    for rec in rows[cols].itertuples(index=False):
        f = ''.join(f'<{c}>{_xml_escape(v)}</{c}>' for c, v in zip(cols, rec) if str(v) != '')
        out.append(f'  <optical><provID>{_xml_escape(provid)}</provID><trkSub>{_xml_escape(provid)}</trkSub>{f}'
                   f'</optical>')
    out.append('</ades>')
    return '\n'.join(out) + '\n'


GRSS_SCRIPT = '''"""Fit HelioLinC3D_GPU linkages with GRSS, starting from the linker's orbits.

Run from this directory after installing GRSS (pip install grss); GRSS downloads its SPICE kernels, debiasing
data and the MPC observatory codes on first use. Usage: python fit_grss.py [trkSub ...]
"""
import json
import sys

import numpy as np
from grss import fit
from grss.fit.fit_optical import deweight_obs

# Weights: True uses the catalogue uncertainties written in the ADES files (rmsRA, rmsDec, rmsCorr);
# False uses GRSS's Veres et al. (2017) scheme, which has no X05 rule and gives 1.5" per observation.
CATALOG_WEIGHTS = True
# 1-sigma of the starting orbit (e, q [au], tp [d], om, w, i [rad]): short arcs, so loose
SIG = np.array([0.05, 0.05, 30.0, 0.05, 0.05, 0.05])

orbits = json.load(open('initial_orbits.json'))
for name in sys.argv[1:] or list(orbits):
    obs = fit.get_optical_obs(name, f'{name}.xml', debias_lowres=None, deweight=False, eliminate=False,
                              accept_weights=CATALOG_WEIGHTS, verbose=False)
    if CATALOG_WEIGHTS:
        obs['sigRA'], obs['sigDec'] = obs['rmsRA'], obs['rmsDec']
        obs['sigCorr'] = obs['rmsCorr'].fillna(0.0)
        obs['sigTime'] = 1.0
    obs = deweight_obs(obs, 5, False)           # sqrt(N/5) per night, as GRSS does by default
    sim = fit.FitSimulation(orbits[name], obs, cov_init=np.diag(SIG**2), n_iter_max=10, de_kernel=440)
    sim.filter_lsq(verbose=False)
    sim.print_summary()
'''


def write_grss(outdir, det, L, ids_column='obsIds', prefix='HL', start=0, mu=GM):
    """One ADES XML file per linkage, `initial_orbits.json` (GRSS cometary dicts) and `fit_grss.py`."""
    os.makedirs(outdir, exist_ok=True)
    rows, names = _rows(det, L, ids_column, prefix, start)
    el = elements(L, mu)
    init = {}
    for k, name in enumerate(names):
        sub = rows[rows.trkSub == name]
        with open(os.path.join(outdir, f'{name}.xml'), 'w') as f:
            f.write(ades_xml(sub, name))
        e = el.iloc[k]
        init[name] = {'t': float(e.epoch), 'e': float(e.e), 'q': float(e.q), 'tp': float(e.tp),
                      'om': float(np.radians(e.node)), 'w': float(np.radians(e.peri)), 'i': float(np.radians(e.i))}
    with open(os.path.join(outdir, 'initial_orbits.json'), 'w') as f:
        json.dump(init, f, indent=1)
    with open(os.path.join(outdir, 'fit_grss.py'), 'w') as f:
        f.write(GRSS_SCRIPT)
    return names


def write_layup(outdir, det, L, ids_column='obsIds', prefix='HL', start=0, submitter='HelioLinC3D_GPU user',
                institution='unknown'):
    """`obs.psv` (ADES PSV) and `guess.psv` (layup orbit rows in CART format) for
    `layup orbitfit obs.psv ADES_psv -pid trkSub -g guess.psv`."""
    os.makedirs(outdir, exist_ok=True)
    rows, names = _rows(det, L, ids_column, prefix, start)
    with open(os.path.join(outdir, 'obs.psv'), 'w') as f:
        f.write('\n'.join(ades.header(submitter, institution) + ades.to_psv(rows)) + '\n')
    g = pd.DataFrame({'trkSub': names,
                      'csq': L.chi2.to_numpy(float) if 'chi2' in L else np.nan,
                      'ndof': L.dof.to_numpy(int) if 'dof' in L else 0,
                      'x': L.x.to_numpy(float), 'y': L.y.to_numpy(float), 'z': L.z.to_numpy(float),
                      'xdot': L.vx.to_numpy(float), 'ydot': L.vy.to_numpy(float), 'zdot': L.vz.to_numpy(float),
                      'epochMJD_TDB': L.epoch.to_numpy(float), 'niter': 0, 'method': 'heliolinc3d_gpu',
                      'flag': 0, 'FORMAT': 'CART'})
    with open(os.path.join(outdir, 'guess.psv'), 'w') as f:
        f.write('|'.join(g.columns) + '\n')
        for rec in g.itertuples(index=False):
            f.write('|'.join(f'{v:.15g}' if isinstance(v, float) else str(v) for v in rec) + '\n')
    return names


WRITERS = {'find_orb': write_find_orb, 'grss': write_grss, 'layup': write_layup}


def export(outdir, det, L, fitters=('find_orb', 'grss', 'layup'), ids_column='obsIds', prefix='HL', start=0):
    """Write inputs for each fitter into `outdir/<fitter>/` plus `outdir/orbits.csv` (trkSub, state, elements).
    Returns the orbits table."""
    os.makedirs(outdir, exist_ok=True)
    L = L.reset_index(drop=True)
    names = [ades.trksub(prefix, start + k) for k in range(len(L))]
    for name in fitters:
        WRITERS[name](os.path.join(outdir, name), det, L, ids_column, prefix, start)
    keep = [c for c in ('n_obs', 'n_nights', 'chi2_red') if c in L]
    orb = pd.concat([pd.DataFrame({'trkSub': names}), L[keep + STATE].reset_index(drop=True),
                     elements(L).reset_index(drop=True)], axis=1)
    orb.to_csv(os.path.join(outdir, 'orbits.csv'), index=False)
    return orb
