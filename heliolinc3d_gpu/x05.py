"""Check which known objects an MPC station (default X05, Rubin) has already reported, using the Small Body
Explorer (https://sbx.dirac.dev), which mirrors the MPC's submission records.

The Explorer is a Dash web app. This module calls two of its server callbacks over HTTP:

- the station page's filter, which returns the ids of the station's submissions, and its submissions table, with
  the earliest and latest observation time in each submission;
- the Object Browser, which runs a DuckDB query over its tables (`orbits`, `ids`, `discovery`, `station_objects`,
  `submission_objects`, `obs_codes`) and returns the matching objects as CSV. A query must return exactly one
  column named `designation` (the unpacked primary provisional designation); the app joins orbital elements.

For each identified linkage we report whether the station has reported the object at all (`x05_reported`), in
which submissions, whether any of those submissions covers the linkage's dates (`x05_same_dates`, judged from
each submission's first and last observation time, so a long submission can flag a linkage it does not contain),
and who discovered the object. The Explorer does not list individual observations, so this cannot prove that the
very same detections were submitted. It is an unofficial service: its layout can change without notice.
"""
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from . import __version__

SBX_URL = 'https://sbx.dirac.dev'
USER_AGENT = f'HelioLinC3D_GPU/{__version__}'
ROW_LIMITS = {20000}           # the Object Browser returns at most this many rows
_HASHED_STYLE = 'station-detail-content-wrapper.style@b3401b890756b496eca90f0978926088b73d6f646eaa68100d37ae0616ed8ae5'


class SBX:
    """Minimal client for the Small Body Explorer's Dash callbacks."""

    def __init__(self, url=SBX_URL, timeout=600, post=None):
        self.url = url.rstrip('/')
        self.timeout = timeout
        self._post = post            # replacement for the HTTP POST (tests): post(body) -> dict
        self._outputs = None

    # -------------------------------------------------------------------------------------- transport
    def _dash(self, body, retries=3):
        if self._post:
            return self._post(body)
        req = urllib.request.Request(self.url + '/_dash-update-component', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'User-Agent': USER_AGENT})
        for k in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as f:
                    return json.loads(f.read())
            except urllib.error.HTTPError as e:
                if k == retries - 1 or (e.code < 500 and e.code != 429):
                    raise RuntimeError(f'Small Body Explorer answered HTTP {e.code}; a query must return only a '
                                       f'"designation" column') from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if k == retries - 1:
                    raise
            time.sleep(2.0 * 2 ** k)

    def _filter_output(self):
        """The station filter callback's output id (it carries a hash that can change with app versions)."""
        if self._outputs is None:
            self._outputs = _HASHED_STYLE
            if not self._post:
                try:
                    req = urllib.request.Request(self.url + '/_dash-dependencies', headers={'User-Agent': USER_AGENT})
                    with urllib.request.urlopen(req, timeout=self.timeout) as f:
                        for c in json.loads(f.read()):
                            if c['output'].startswith('..station-detail-filtered-state.data...'):
                                self._outputs = c['output'][len('..station-detail-filtered-state.data...'):-2]
                except (OSError, ValueError, KeyError):
                    pass                     # keep the known output id
        return self._outputs

    # ----------------------------------------------------------------------------------------- queries
    def query(self, sql):
        """Run an Object Browser query (must return one column `designation`). Returns a DataFrame with the
        designations and the app's orbit columns; empty if nothing matched."""
        body = {'output': '..object-browser-results.children...object-browser-csv-store.data..',
                'outputs': [{'id': 'object-browser-results', 'property': 'children'},
                            {'id': 'object-browser-csv-store', 'property': 'data'}],
                'inputs': [{'id': 'object-browser-run', 'property': 'n_clicks', 'value': 1},
                           {'id': 'object-browser-url-sql', 'property': 'data', 'value': None}],
                'state': [{'id': 'object-browser-sql', 'property': 'value', 'value': sql},
                          {'id': 'object-browser-col-prefs', 'property': 'data', 'value': None}],
                'changedPropIds': ['object-browser-run.n_clicks']}
        r = self._dash(body)
        st = r.get('response', {}).get('object-browser-csv-store', {}).get('data')
        if not st:
            res = json.dumps(r.get('response', {}).get('object-browser-results', ''))
            if 'error' in res.lower():
                raise RuntimeError(f'Small Body Explorer query failed: {res[:300]}')
            return pd.DataFrame(columns=['designation'])
        return pd.read_csv(io.StringIO(st), dtype={'designation': str}) if isinstance(st, str) else pd.DataFrame(st)

    def station_state(self, stn='X05', start='1990-01-01', end='2100-01-01'):
        style = self._filter_output()
        body = {'output': f'..station-detail-filtered-state.data...{style}..',
                'outputs': [{'id': 'station-detail-filtered-state', 'property': 'data'},
                            {'id': style.split('.')[0], 'property': style.split('.', 1)[1]}],
                'inputs': [{'id': 'station-detail-station', 'property': 'value', 'value': stn},
                           {'id': 'station-detail-date-range', 'property': 'start_date', 'value': start},
                           {'id': 'station-detail-date-range', 'property': 'end_date', 'value': end}],
                'changedPropIds': []}
        return self._dash(body)['response']['station-detail-filtered-state']['data']

    def submissions(self, stn='X05', start='1990-01-01', end='2100-01-01'):
        """The station's submissions: submission_id, date, objects, obs, earliest_obs, latest_obs (UTC)."""
        state = self.station_state(stn, start, end)
        body = {'output': 'station-detail-submissions-table.children',
                'outputs': {'id': 'station-detail-submissions-table', 'property': 'children'},
                'inputs': [{'id': 'station-detail-filtered-state', 'property': 'data', 'value': state}],
                'changedPropIds': []}
        r = self._dash(body)
        rows = _find_key(r, 'rowData') or []
        df = pd.DataFrame(rows)
        if not len(df):
            ids = state.get('filtered_sub_ids', [])
            return pd.DataFrame({'submission_id': ids, 'date': [s[:10] for s in ids],
                                 'earliest_obs': pd.NaT, 'latest_obs': pd.NaT})
        df = df.rename(columns={'Date': 'date', 'Objects': 'objects', 'Obs': 'obs', 'Earliest Obs': 'earliest_obs',
                                'Latest Obs': 'latest_obs', 'Discoveries': 'discoveries'})
        for c in ('earliest_obs', 'latest_obs'):
            df[c] = pd.to_datetime(df[c], errors='coerce')
        return df


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _sql_list(xs):
    return ','.join("'" + str(x).replace("'", "''") + "'" for x in xs)


def _chunks(xs, n):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _pairs(sbx, sql_left, sql_right_from_where):
    """Run a query that returns `<left> || '|' || <right> AS designation` and split it into pairs. The Object Browser
    returns only a `designation` column, so two fields are packed into it."""
    q = f"SELECT DISTINCT {sql_left} || '|' || {sql_right_from_where}"
    d = sbx.query(q).designation.astype(str)
    if len(d) in ROW_LIMITS:
        raise RuntimeError(f'Small Body Explorer returned exactly {len(d)} rows, probably truncated; use smaller chunks')
    return [tuple(x.split('|', 1)) for x in d if '|' in x]


def station_reports(designations, stn='X05', since=None, client=None, chunk=100):
    """For each designation: the submissions of station `stn` that contain it (optionally only those sent on or
    after `since`, 'YYYY-MM-DD'), and its discovery station.

    Returns (per-designation DataFrame with `designation`, `x05_submissions` (list), `x05_reported`,
    `discovery_stn`; the station's submissions table)."""
    sbx = client or SBX()
    des = sorted({d for d in designations if isinstance(d, str) and d})
    subs = sbx.submissions(stn)
    if since:
        subs = subs[subs.submission_id.str[:10] >= since].reset_index(drop=True)
    sub_set = set(subs.submission_id)
    found = {d: set() for d in des}
    disc = {}
    for part in _chunks(des, chunk):
        lst = _sql_list(part)
        for sid, d in _pairs(sbx, 'submission_id', f"designation AS designation FROM submission_objects "
                                                   f"WHERE designation IN ({lst}) "
                                                   f"AND submission_id IN ({_sql_list(sorted(sub_set))})"):
            if sid in sub_set and d in found:
                found[d].add(sid)
        for d, st in _pairs(sbx, 'primary_designation', f"discovery_stn AS designation FROM discovery "
                                                        f"WHERE primary_designation IN ({lst})"):
            disc[d] = st
    rep = pd.DataFrame({'designation': des,
                        'x05_submissions': [sorted(found[d]) for d in des],
                        'discovery_stn': [disc.get(d, '') for d in des]})
    rep['x05_reported'] = rep.x05_submissions.map(len) > 0
    return rep, subs


def check_linkages(linkages, det, stn='X05', since=None, client=None, ids_column='obsIds',
                   designation_column='known_designation'):
    """Add X05 columns to identified linkages: `x05_reported` (the station has reported the object),
    `x05_same_dates` (one of those submissions spans the linkage's first or last detection time),
    `x05_submissions` (ids, ';'-separated) and `discovery_stn`.

    Returns (linkages with the added columns, the station's submissions table)."""
    from astropy.time import Time
    out = linkages.reset_index(drop=True).copy()
    des = out[designation_column].fillna('').astype(str) if designation_column in out else pd.Series([''] * len(out))
    rep, subs = station_reports(des[des != ''].unique(), stn, since, client)
    rep = rep.set_index('designation')
    pos = pd.Index(det.obsId.values)
    tcol = 'midpointMjdTai' if 'midpointMjdTai' in det else 'time'
    t = det[tcol].values.astype(float)
    span = subs.set_index('submission_id')[['earliest_obs', 'latest_obs']] if len(subs) else None
    reported, same, sids, dstn = [], [], [], []
    for ids, d in zip(out[ids_column], des):
        if not d or d not in rep.index:
            reported.append(False); same.append(False); sids.append(''); dstn.append('')
            continue
        r = rep.loc[d]
        s = list(r.x05_submissions)
        reported.append(bool(s)); sids.append(';'.join(s)); dstn.append(r.discovery_stn)
        rr = pos.get_indexer(np.asarray(ids))
        tt = t[rr[rr >= 0]]
        ok = False
        if len(tt) and span is not None and s:
            t0, t1 = (pd.Timestamp(x) for x in Time([tt.min(), tt.max()], format='mjd',
                                                     scale='tai' if tcol == 'midpointMjdTai' else 'tdb').utc.datetime)
            sp = span.reindex(s)
            ok = bool(((sp.earliest_obs <= t1 + pd.Timedelta(minutes=1)) &
                       (sp.latest_obs >= t0 - pd.Timedelta(minutes=1))).fillna(True).any())
        same.append(ok)
    out[f'{stn.lower()}_reported'] = reported
    out[f'{stn.lower()}_same_dates'] = same
    out[f'{stn.lower()}_submissions'] = sids
    out['discovery_stn'] = dstn
    return out, subs
