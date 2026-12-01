"""Verify held-out cohorts and summarize the frozen-head geometry interventions."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median

from summarize_multiscene_gaussians import METRICS


def read(path):
    return json.loads(path.read_text())


def index(rows, columns, expected):
    lookup = {tuple(tuple(row[k]) if isinstance(row[k], list) else row[k] for k in columns):row
              for row in rows}
    if len(lookup) != len(rows) or lookup.keys() != expected:
        raise ValueError(f'Found {len(lookup)} unique windows, expected {len(expected)}')
    return list(lookup.values())


def groups(rows, scores, metadata, source_key, predicted, calibrated):
    variants = tuple(scores(rows[0]))
    base = scores(rows[0])[predicted]
    if calibrated not in variants or not set(METRICS) <= base.keys():
        raise ValueError('Missing baseline or calibrated geometry control')
    if any(scores(row).keys() != set(variants) for row in rows):
        raise ValueError('Some windows have missing interventions')
    output = {'windows': len(rows), 'arms': {}}
    for name in variants:
        against = calibrated if 'reference_depth' in name or name=='zero_calibrated' else predicted
        means, changes, wins = {}, {}, {}
        for metric, direction in METRICS.items():
            pairs = [(scores(row)[name][metric], scores(row)[against][metric]) for row in rows]
            if any(not isfinite(a) or not isfinite(b) for a,b in pairs):
                raise ValueError(f'Nonfinite {name}/{metric}')
            delta = [a-b for a,b in pairs]
            means[metric] = fmean(a for a,_ in pairs)
            changes[metric] = fmean(delta)
            wins[metric] = sum(direction*d>0 for d in delta)
        output['arms'][name] = dict(scores=means, compared_with=against, delta=changes, improved_windows=wins)
    clips = {source_key(row):metadata(row) for row in rows}
    sources = [(fraction,scale) for clip in clips.values()
               for fraction,scale in zip(clip['source_depth_support'],clip['source_depth_scale'],strict=True)]
    scales = [scale for fraction,scale in sources if fraction>0]
    output['source_depth'] = dict(scored_sources=len(scales),total_sources=len(sources),
                                  median_support=median(fraction for fraction,_ in sources),
                                  median_scale_with_reference=median(scales) if scales else None)
    return output


def summarize(run, wide, mvsec_reference):
    report = read(run/'dsec.json')
    camera_file = wide/'cameras.json'
    if report['camera_manifest_sha256'] != sha256(camera_file.read_bytes()).hexdigest():
        raise ValueError('DSEC geometry controls used a different camera manifest')
    manifest = read(camera_file)
    expected = {(name,tuple(span['frames'][i] for i in manifest['source_offsets']),span['frames'][j])
                for name, sequence in manifest['sequences'].items() for span in sequence['windows']
                for j in manifest['target_offsets']}
    rows = index(report['results'], ('sequence','sources','target'), expected)
    if len(rows) != 84 or len({(row['sequence'],*row['sources']) for row in rows}) != 21:
        raise ValueError('DSEC wide evaluation requires 84 targets and 21 source pairs')
    partitions = {'all':rows, 'interpolation':[row for row in rows if row['target_offset']<50],
                  'extrapolation':[row for row in rows if row['target_offset']>50],
                  'strict_holdout':[row for row in rows if not manifest['sequences'][row['sequence']]['used_as_validation']]}
    dsec = {name: groups(items,lambda r:r['scores'],lambda r:r,lambda r:(r['sequence'],*r['sources']),
                         'epf_predicted','epf_reference')
            for name,items in partitions.items()}
    ref = read(mvsec_reference)
    expected = {(r['flight'],r['start'],tuple(r['sources']),r['target']) for r in ref}
    rows = index(read(run/'mvsec.json'),('flight','start','sources','target'),expected)
    expected_k = {(r['flight'],r['start']):r['query_raster_intrinsics'] for r in ref}
    if len(rows)!=72 or any(r['query_raster_intrinsics'] != expected_k[r['flight'],r['start']] for r in rows):
        raise ValueError('MVSEC controls must use the archived 72 queries and the same raster intrinsics')
    partitions = {'all':rows} | {flight:[r for r in rows if r['flight']==flight] for flight in sorted({r['flight'] for r in rows})}
    baselines = {'matched','matched_calibrated','zero','zero_calibrated'}
    mvsec = {name:groups(items,lambda r:{k:v for k,v in r.items() if k in baselines or (
                       k.startswith('geometry_') and k!='geometry_reference')},
                       lambda r:r['geometry_reference'],lambda r:(r['flight'],r['start']),
                       'matched','matched_calibrated')
             for name,items in partitions.items()}
    return dict(weights_sha256=report['weights_sha256'],dsec=dsec,mvsec=mvsec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','wide','mvsec_reference','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = summarize(args.run,args.wide,args.mvsec_reference)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
