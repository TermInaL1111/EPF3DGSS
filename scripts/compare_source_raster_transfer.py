"""Measure whether better source appearance transfers to the same held-out query."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from select_geometry_interpolation import digest
from summarize_source_raster_details import MODES, SUPPORT, metrics
from summarize_visibility_fusion import indexed, read_json


ARMS = ('original', 'query', 'aligned')
CONTRASTS = (('query', 'original'), ('aligned', 'query'))
MEASURES = ('source_psnr', 'source_psnr_pooled', 'horizontal_gradient_mae',
            'vertical_gradient_mae', 'query_psnr')


def summarize_group(keys, rows, support):
    coverage = [support[key] for key in keys]
    report = dict(queries=len(keys), sequences=len({key[0] for key in keys}),
                  active_pixels_range=[min(coverage), max(coverage)],
                  keys=[list(key) for key in keys], contrasts={})
    for arm, control in CONTRASTS:
        stats = {}
        for mode in MODES:
            candidate = metrics([rows[arm][key] for key in keys], mode)
            reference = metrics([rows[control][key] for key in keys], mode)
            query_gains = [rows[arm][key][f'{mode}_psnr'] - rows[control][key][f'{mode}_psnr'] for key in keys]
            better_source, better_both = 0, 0
            for key, query_gain in zip(keys, query_gains, strict=True):
                before = rows[control][key][f'{mode}_source_raster']
                after = rows[arm][key][f'{mode}_source_raster']
                improved = sum(after['squared_error']) < sum(before['squared_error'])
                better_source += improved
                better_both += improved and query_gain > 0
            stats[mode] = dict(delta={metric: candidate[metric] - reference[metric] for metric in MEASURES},
                               source_improved=better_source, query_improved=sum(gain > 0 for gain in query_gains),
                               both_improved=better_both)
        stats['event_dependent_query_delta'] = (stats['matched']['delta']['query_psnr']
                                                - stats['zero']['delta']['query_psnr'])
        report['contrasts'][f'{arm}_vs_{control}'] = stats
    return report


def compare(audit_path, coverage_path, reports):
    audit, coverage = read_json(audit_path), read_json(coverage_path)
    rows = {}
    input_hashes = {arm: digest(path) for arm, path in zip(ARMS, reports, strict=True)}
    for arm, path in zip(ARMS, reports, strict=True):
        if input_hashes[arm] != audit['arms'][arm]['report_sha256']:
            raise ValueError(f'{arm}: source raster report differs from the verified evaluation')
        rows[arm] = indexed(read_json(path), 'sequence', 'frame')
    original = rows['original']
    if len(original) != audit['validation_queries'] or any(arm.keys() != original.keys() for arm in rows.values()):
        raise ValueError('Source transfer must use the same fixed validation queries')

    activity = {(row['sequence'], tuple(row['source_frames'])): fmean(p['active_pixels'] for p in row['packets'])
                for row in coverage['source_support']}
    support = {}
    for key, row in original.items():
        support[key] = activity[key[0], tuple(row['sources'])]
        reference = row['matched_source_raster']
        for arm, arm_rows in rows.items():
            current = arm_rows[key]
            if (current['sources'] != row['sources'] or current['target'] != row['target']
                    or any(current[f'{mode}_source_raster'][field] != reference[field]
                           for mode in MODES for field in SUPPORT)):
                raise ValueError(f'{arm}/{key}: query or source pixel support changed')

    cohorts = {}
    for domain, expected in (('dsec', 27), ('eventscape', 117)):
        keys = sorted((key for key in original if key[0].startswith('Town') == (domain == 'eventscape')),
                      key=lambda key: (support[key], key))
        if len(keys) != (1 if audit['stage'] == 24 else expected):
            raise ValueError(f'{domain}: unexpected number of validation queries')
        cohorts[domain] = dict(all=summarize_group(keys, rows, support))
        if audit['stage'] != 24:
            for label, indices in zip(('low', 'middle', 'high'), np.array_split(np.arange(len(keys)), 3), strict=True):
                group = summarize_group([keys[i] for i in indices], rows, support)
                fixed = coverage['bins'][f'{domain}_short'][label]
                if group['queries'] != fixed['queries'] or group['active_pixels_range'] != fixed['active_pixels_range']:
                    raise ValueError(f'{domain}/{label}: registered event coverage changed')
                cohorts[domain][label] = group
    return dict(stage=audit['stage'], source_audit_sha256=digest(audit_path), event_coverage_sha256=digest(coverage_path),
                reports_sha256=input_hashes, cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'coverage', *ARMS, 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.audit, args.coverage, [getattr(args, arm) for arm in ARMS])
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
