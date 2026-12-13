"""From linker output to MPC submission files for Rubin (X05) data, in one pipeline.

Steps (each can be switched off):

1. **SARC check** (`sarc.check_linkages`): Rubin's SARC rules and the MPC ITF-to-ITF rules; picks the detections
   to submit and one linkage per object (`sarc_unique`).
2. **Known objects** (`identify.identify`): JPL sb_ident predictions for a few covering exposures; a linkage is
   known when its detections lie within `radius_arcsec` of the same catalogued object in every queried exposure.
3. **Already reported by X05** (`x05.check_linkages`): for identified linkages, whether Rubin (X05) has already
   reported the object to the MPC, and whether one of those submissions spans the linkage's dates (Small Body
   Explorer, sbx.dirac.dev).
4. **ADES** (`ades`): unknown, SARC-passing linkages as ADES PSV with trkSubs (`new.psv`), in batches of at most
   10,000 objects and 100 MB, each X05 row checked against the catalogue as Rubin's ssp-vet does. Optionally,
   known objects not yet reported by X05 for these dates go to `known.psv` with their designations.

Every linkage gets a `status`:

| status | meaning | written to |
| --- | --- | --- |
| `new` | passes SARC, no known object matches | new.psv |
| `known_not_reported` | known object, X05 has not reported it | known.psv with `known='designated'` |
| `known_reported_other_dates` | known, X05 reported it in submissions that do not span these dates | known.psv with `known='designated'` |
| `known_reported_same_dates` | known, an X05 submission with this object spans these dates | - |
| `known_unchecked` | known, X05 check switched off | known.psv with `known='designated'` |
| `uncertain_identification` | matched a known object in some but not all queried exposures, or several objects | - |
| `duplicate` | passes SARC but shares detections with a better linkage | - |
| `fails_sarc` | fails the SARC / MPC criteria (see `sarc_reason`) | - |

Known objects are not sent as new objects; X05 detections of known objects are normally reported by Rubin.
"""
import json
import os

import numpy as np
import pandas as pd

from . import __version__, ades, sarc


def run(det, linkages, outdir, submitter=None, institution=None, measurers=(), funding=None,
        comment='Rubin Prompt Products Database DiaSources', trksub_prefix='HL', trksub_start=0,
        chi2_max=10.0, sigma='catalog', identify_known=True, radius_arcsec=2.0, per_link=1, mpc_code='X05',
        check_x05=True, x05_since=None, known='skip', max_objects=ades.MAX_OBJECTS, max_bytes=ades.MAX_BYTES,
        cache_dir=None, write=True, fetch=None, sbx_client=None, log=print, known_column=None):
    """Run the pipeline. Returns (per-linkage report DataFrame, summary dict). See the module docstring."""
    os.makedirs(outdir, exist_ok=True)
    cache_dir = cache_dir or os.path.join(outdir, 'cache')
    res = linkages.reset_index(drop=True)
    if chi2_max is not None and len(res) and 'chi2_red' in res:
        res = res[res.chi2_red < chi2_max].reset_index(drop=True)
    log(f'{len(linkages)} linkages, {len(res)} with chi2_red < {chi2_max}')

    # 1. SARC
    with np.errstate(all='ignore'):
        rep = sarc.check_linkages(det, res, sigma=sigma, known_column=known_column)
    log(f'SARC: {int(rep.sarc_ok.sum())} pass, {int(rep.sarc_unique.sum())} without shared detections')

    # 2. known objects
    if identify_known and len(rep):
        from . import identify
        rep, fields = identify.identify(det, rep, 'obsIds', mpc_code, radius_arcsec, per_link, cache_dir=cache_dir,
                                        fetch=fetch,
                                        progress=lambda i, n, v: log(f'JPL sb_ident: exposure {i + 1}/{n} ({v})'))
        fields.to_csv(os.path.join(outdir, 'identify_exposures.csv'), index=False)
        log(f'known objects: {int(rep.known.sum())} linkages identified, '
            f'{int(((rep.known_matched > 0) & ~rep.known).sum())} uncertain')
    else:
        rep['known'] = False
        rep['known_matched'] = 0
        rep['known_designation'] = ''
        rep['known_number'] = ''

    # 3. X05 reports
    x = mpc_code.lower()
    if check_x05 and identify_known and rep.known.any():
        from . import x05
        sub = rep[rep.known]
        chk, subs = x05.check_linkages(sub, det, mpc_code, x05_since, sbx_client)
        for c in (f'{x}_reported', f'{x}_same_dates', f'{x}_submissions', 'discovery_stn'):
            rep[c] = pd.Series(chk[c].values, index=sub.index).reindex(rep.index)
        rep[f'{x}_reported'] = rep[f'{x}_reported'].fillna(False).astype(bool)
        rep[f'{x}_same_dates'] = rep[f'{x}_same_dates'].fillna(False).astype(bool)
        rep[[f'{x}_submissions', 'discovery_stn']] = rep[[f'{x}_submissions', 'discovery_stn']].fillna('')
        subs.to_csv(os.path.join(outdir, f'{x}_submissions.csv'), index=False)
        log(f'{mpc_code}: {int(rep[f"{x}_reported"].sum())} known linkages already reported by {mpc_code}, '
            f'{int(rep[f"{x}_same_dates"].sum())} in submissions spanning the same dates')
        checked = True
    else:
        checked = False

    # status
    st = np.full(len(rep), 'fails_sarc', dtype=object)
    st[rep.sarc_ok.values & ~rep.sarc_unique.values] = 'duplicate'
    unique = rep.sarc_unique.values
    uncertain = (rep.known_matched.values > 0) & ~rep.known.values
    st[unique & ~rep.known.values & ~uncertain] = 'new'
    st[unique & uncertain] = 'uncertain_identification'
    kn = unique & rep.known.values
    if checked:
        same, reported = rep[f'{x}_same_dates'].values, rep[f'{x}_reported'].values
        st[kn & same] = 'known_reported_same_dates'
        st[kn & reported & ~same] = 'known_reported_other_dates'
        st[kn & ~reported] = 'known_not_reported'
    else:
        st[kn] = 'known_unchecked'
    rep['status'] = st

    # 4. ADES
    written = {}
    new = rep[rep.status == 'new'].reset_index(drop=True)
    next_trksub = trksub_start + len(new)
    if write and submitter and institution:
        head = ades.header(submitter, institution, measurers, funding, comment)
        rows = ades.ades_rows(det, new, 'submit_obsIds', trksub_prefix, trksub_start)
        if len(rows):
            written['new'] = ades.write_batches(os.path.join(outdir, 'new.psv'), rows, head, det, max_objects,
                                                max_bytes)
        rep['trkSub'] = ''
        rep.loc[rep.status == 'new', 'trkSub'] = [ades.trksub(trksub_prefix, trksub_start + i)
                                                  for i in range(len(new))]
        if known == 'designated':
            ok = rep.status.isin(['known_not_reported', 'known_reported_other_dates', 'known_unchecked'])
            kk = rep[ok].reset_index(drop=True)
            des = [(n if n else '', '' if n else d) for n, d in zip(kk.known_number, kk.known_designation)]
            rows = ades.ades_rows(det, kk, 'submit_obsIds', designations=des)
            if len(rows):
                written['known'] = ades.write_batches(os.path.join(outdir, 'known.psv'), rows, head, det,
                                                      max_objects, max_bytes)
    elif write:
        log('no --submitter/--institution: report only, no ADES files')

    summary = {'version': __version__, 'linkages_in': int(len(linkages)), 'linkages_checked': int(len(rep)),
               'status': {k: int(v) for k, v in rep.status.value_counts().items()},
               'known_linkages': int(rep.known.sum()), 'written': written,
               'trksub_prefix': trksub_prefix, 'trksub_first': trksub_start, 'next_trksub_start': next_trksub}
    if write:
        from .cli import write_result
        write_result(rep, os.path.join(outdir, 'report.csv'))
        with open(os.path.join(outdir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
    return rep, summary
