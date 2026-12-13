"""Identify linkages with known asteroids and comets through JPL's Small-Body Identification API (sb_ident).

For each linkage we need the predicted positions of known objects at the time of one of its exposures. Rather than
query every linkage, the exposures to query are chosen by a greedy set cover: the exposure that contains detections
of the most still-uncovered linkages first, until every linkage is covered `per_link` times. On Rubin data a few
exposures usually cover hundreds of linkages (6 exposures covered all 634 linkages of a 4-week PPDB run). Each
exposure is one sb_ident call for a field that spans its detections, with precise ("two-pass") positions.

A linkage is identified with an object when, in every queried exposure that holds its detections, one of them lies
within `radius_arcsec` of the same object. Different objects in different exposures mark it `known_conflict`.

API documentation: https://ssd-api.jpl.nasa.gov/doc/sb_ident.html. Results are cached as JSON in `cache_dir`.
"""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd

from . import __version__

JPL_SB_IDENT = 'https://ssd-api.jpl.nasa.gov/sb_ident.api'
USER_AGENT = f'HelioLinC3D_GPU/{__version__}'


# ------------------------------------------------------------------------------------------- choose exposures

def exposure_key(det):
    """Exposure id per detection: `visit` if present, else the time rounded to 1e-6 d plus `station`."""
    if 'visit' in det:
        return det.visit.values
    st = det.station.values if 'station' in det else np.zeros(len(det), int)
    return np.array([f'{s}:{t:.6f}' for s, t in zip(st, det.time.values.astype(float))])


def covering_exposures(det, linkages, ids_column='obsIds', per_link=1):
    """Greedy set cover: exposures such that each linkage has detections in `per_link` of them (or in all of its
    exposures if it has fewer). Returns (list of exposure ids, list of per-linkage exposure sets)."""
    pos = pd.Index(det.obsId.values)
    key = exposure_key(det)
    sets = []
    for ids in linkages[ids_column]:
        r = pos.get_indexer(np.asarray(ids))
        sets.append(set(key[r[r >= 0]].tolist()))
    need = {k: min(per_link, len(s)) for k, s in enumerate(sets) if s}
    chosen = []
    taken = [set() for _ in sets]
    while need:
        c = Counter(v for k in need for v in sets[k] - taken[k])
        v, _ = c.most_common(1)[0]
        chosen.append(v)
        for k in list(need):
            if v in sets[k]:
                taken[k].add(v)
                need[k] -= 1
                if need[k] <= 0:
                    del need[k]
    return chosen, sets


# --------------------------------------------------------------------------------------------- sb_ident calls

def _sexagesimal(ra_deg, dec_deg):
    """sb_ident field centre: RA as hh-mm-ss.ss, Dec as [M]dd-mm-ss.s (M for negative)."""
    h = (ra_deg % 360.0) / 15.0
    hh, mm = int(h), int((h % 1) * 60)
    ss = ((h * 60) % 1) * 60
    if ss >= 59.995:
        ss, mm = 0.0, mm + 1
    if mm >= 60:
        mm, hh = 0, (hh + 1) % 24
    a = abs(dec_deg)
    dd, dm = int(a), int((a % 1) * 60)
    ds = ((a * 60) % 1) * 60
    if ds >= 59.95:
        ds, dm = 0.0, dm + 1
    if dm >= 60:
        dm, dd = 0, dd + 1
    return f'{hh:02d}-{mm:02d}-{ss:05.2f}', f'{"M" if dec_deg < 0 else ""}{dd:02d}-{dm:02d}-{ds:04.1f}'


def field_params(d, mpc_code='X05', pad_deg=0.05, sb_kind='a', vmag_lim=None):
    """sb_ident query parameters for the detections `d` of one exposure: a square field that spans them."""
    from astropy.time import Time
    ra, dec = d.RA.values.astype(float), d.DEC.values.astype(float)
    # centre on the circular mean of RA so fields across RA = 0 work
    rc = np.degrees(np.arctan2(np.sin(np.radians(ra)).mean(), np.cos(np.radians(ra)).mean())) % 360.0
    dra = ((ra - rc + 180.0) % 360.0) - 180.0
    ra_c = (rc + 0.5 * (dra.min() + dra.max())) % 360.0
    dec_c = 0.5 * (dec.min() + dec.max())
    hw = max(0.5 * (dra.max() - dra.min()) * np.cos(np.radians(dec_c)), 0.5 * (dec.max() - dec.min())) + pad_deg
    if 'midpointMjdTai' in d:
        t = Time(float(d.midpointMjdTai.values[0]), format='mjd', scale='tai')
    else:
        t = Time(float(d.time.values[0]), format='mjd', scale='tdb')
    ra_s, dec_s = _sexagesimal(ra_c, dec_c)
    p = {'sb-kind': sb_kind, 'mpc-code': mpc_code, 'obs-time': t.utc.strftime('%Y-%m-%d_%H:%M:%S'),
         'fov-ra-center': ra_s, 'fov-dec-center': dec_s,
         'fov-ra-hwidth': f'{hw:.4f}', 'fov-dec-hwidth': f'{hw:.4f}',
         'two-pass': 'true', 'suppress-first-pass': 'true', 'req-elem': 'false'}
    if vmag_lim is not None:
        p['vmag-lim'] = f'{vmag_lim:g}'
    return p


def http_get_json(url, params, timeout=600, retries=3):
    """GET `url`?`params` and parse JSON; retries on network errors and HTTP 5xx/429."""
    q = url + '?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(q, headers={'User-Agent': USER_AGENT})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.loads(f.read())
        except urllib.error.HTTPError as e:
            body = e.read()[:400].decode('utf8', 'replace')
            if e.code < 500 and e.code != 429:
                raise RuntimeError(f'HTTP {e.code} from {url}: {body}') from None
            if k == retries - 1:
                raise RuntimeError(f'HTTP {e.code} from {url}: {body}') from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == retries - 1:
                raise
        time.sleep(2.0 * 2 ** k)


def sb_ident(params, cache_dir=None, fetch=None):
    """One sb_ident call, cached as JSON by its parameters. `fetch(url, params)` replaces the HTTP call (tests)."""
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        h = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
        path = os.path.join(cache_dir, f'sb_ident_{h}.json')
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    js = (fetch or http_get_json)(JPL_SB_IDENT, params)
    if path:
        with open(path, 'w') as f:
            json.dump({'params': params, **js}, f)
    return js


_NAME = re.compile(r'^\s*(?:(\d+)\s*)?(.*?)\s*(?:\(([^()]*)\))?\s*$')


def split_name(name):
    """JPL object name -> (number or '', provisional designation or name). Examples:
    '4205 David Hughes (1985 YP)' -> ('4205', '1985 YP'); '(2021 QZ27)' -> ('', '2021 QZ27');
    'P/2019 LD2 (ATLAS)' -> ('', 'P/2019 LD2')."""
    name = str(name).strip()
    m = re.match(r'^(\d+)\s+.*\(([^()]+)\)\s*$', name)
    if m:
        return m.group(1), m.group(2).strip()
    m = re.match(r'^\(([^()]+)\)\s*$', name)
    if m:
        return '', m.group(1).strip()
    m = re.match(r'^(\d+)\s*$', name)
    if m:
        return m.group(1), ''
    if re.match(r'^\d*[PCDXI]/', name):          # comets: keep the designation, drop the name in brackets
        return '', re.sub(r'\s*\([^()]*\)\s*$', '', name)
    m = re.match(r'^(\d+)\s+(.+)$', name)       # '1 Ceres' with no provisional designation shown
    if m:
        return m.group(1), m.group(2).strip()
    return '', name


def _deg_ra(s):
    h, m, x = (float(v) for v in str(s).split(':'))
    return 15.0 * (h + m / 60.0 + x / 3600.0)


def _deg_dec(s):
    g = re.match(r'\s*([+-]?)(\d+)\s+(\d+)\'\s*([\d.]+)', str(s))
    v = float(g.group(2)) + float(g.group(3)) / 60.0 + float(g.group(4)) / 3600.0
    return -v if g.group(1) == '-' else v


def parse_sb_ident(js):
    """Objects in an sb_ident answer: name, number, designation, ra, dec [deg], V, ra_rate, dec_rate ["/h]."""
    data = js.get('data_second_pass') or js.get('data_first_pass') or []
    fields = js.get('fields_second') or js.get('fields_first') or []
    cols = {f: i for i, f in enumerate(fields)}
    def num(r, key):
        v = r[cols[key]] if key in cols else None
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    rows = []
    for r in data:
        n, des = split_name(r[0])
        rows.append({'name': r[0], 'number': n, 'designation': des, 'ra': _deg_ra(r[1]), 'dec': _deg_dec(r[2]),
                     'V': num(r, 'Visual magnitude (V)'), 'ra_rate': num(r, 'RA rate ("/h)'),
                     'dec_rate': num(r, 'Dec rate ("/h)')})
    return pd.DataFrame(rows, columns=['name', 'number', 'designation', 'ra', 'dec', 'V', 'ra_rate', 'dec_rate'])


# ------------------------------------------------------------------------------------------------ identify

def identify(det, linkages, ids_column='obsIds', mpc_code='X05', radius_arcsec=2.0, per_link=1, pad_deg=0.05,
             sb_kind='a', vmag_lim=None, cache_dir=None, fetch=None, progress=None):
    """Identify linkages with known objects (JPL sb_ident).

    Args:
        det: detections with `obsId`, `RA`, `DEC`, `time` (or `midpointMjdTai`) and preferably `visit`.
        linkages: table with an obsId-list column `ids_column`.
        mpc_code: observatory code of the detections (all detections must come from it).
        radius_arcsec: largest distance between a detection and a known object's predicted position.
        per_link: number of exposures per linkage to check (more makes identifications more certain).
        sb_kind: 'a' asteroids, 'c' comets (sb_ident's sb-kind); None for both.
        cache_dir: directory for cached sb_ident answers (re-runs need no network).
        fetch: replacement for the HTTP call, `fetch(url, params) -> dict` (tests, other transports).
        progress: callable(i, n, exposure) called before each query.

    Returns:
        (linkages with added columns, table of the queried exposures). Added columns: `known` (bool),
        `known_name`, `known_number`, `known_designation`, `known_sep_arcsec` (largest of the per-exposure
        matches), `known_V`, `known_checked` (exposures queried), `known_matched` (exposures with a match),
        `known_conflict` (different objects in different exposures).
    """
    det = det.reset_index(drop=True)
    key = exposure_key(det)
    chosen, sets = covering_exposures(det, linkages, ids_column, per_link)
    pos = pd.Index(det.obsId.values)
    link_rows = [pos.get_indexer(np.asarray(ids)) for ids in linkages[ids_column]]
    link_rows = [r[r >= 0] for r in link_rows]

    fields = {}
    log = []
    kinds = [sb_kind] if sb_kind else ['a', 'c']
    for i, v in enumerate(chosen):
        if progress:
            progress(i, len(chosen), v)
        d = det[key == v]
        objs = []
        for kind in kinds:
            p = field_params(d, mpc_code, pad_deg, kind, vmag_lim)
            js = sb_ident(p, cache_dir, fetch)
            objs.append(parse_sb_ident(js))
        o = pd.concat(objs, ignore_index=True) if objs else parse_sb_ident({})
        fields[v] = o
        log.append({'exposure': v, 'n_known': len(o), 'obs_time_utc': p['obs-time'],
                    'ra_center': p['fov-ra-center'], 'dec_center': p['fov-dec-center'],
                    'half_width_deg': float(p['fov-ra-hwidth'])})

    out = linkages.reset_index(drop=True).copy()
    res = []
    chosen_set = set(chosen)
    for k, r in enumerate(link_rows):
        hits = []
        checked = 0
        for v in sets[k] & chosen_set:
            o = fields[v]
            checked += 1
            if not len(o):
                continue
            rr = r[key[r] == v]
            ra, dec = det.RA.values[rr].astype(float), det.DEC.values[rr].astype(float)
            dra = ((o.ra.values[None, :] - ra[:, None] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec))[:, None]
            sep = 3600.0 * np.hypot(dra, o.dec.values[None, :] - dec[:, None])
            j = np.unravel_index(np.argmin(sep), sep.shape)
            if sep[j] <= radius_arcsec:
                hits.append((o.name.values[j[1]], sep[j], j[1], v))
        names = {h[0] for h in hits}
        rec = {'known': False, 'known_name': '', 'known_number': '', 'known_designation': '',
               'known_sep_arcsec': np.nan, 'known_V': np.nan, 'known_checked': checked,
               'known_matched': len(hits), 'known_conflict': len(names) > 1}
        if hits and len(names) == 1 and len(hits) == checked:
            o = fields[hits[0][3]].iloc[hits[0][2]]
            rec.update(known=True, known_name=o['name'], known_number=o['number'], known_designation=o['designation'],
                       known_sep_arcsec=max(h[1] for h in hits), known_V=o['V'])
        res.append(rec)
    add = pd.DataFrame(res, index=out.index)
    for c in add.columns:
        out[c] = add[c].values
    return out, pd.DataFrame(log)
