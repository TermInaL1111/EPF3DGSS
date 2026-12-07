"""Verify fixed-budget OTG allocation and summarize paired image metrics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames
from summarize_dvlt_feature_swap import check_replay, hashes
from summarize_gaussian_adapters import means
from summarize_visibility_fusion import indexed, read_json, score


MODES = ('activity', 'entropy')


def sequence_interval(rows, baseline, candidate):
    groups = defaultdict(list)
    for key, row in rows.items():
        groups[key[0]].append(score(row, candidate, 'psnr') - score(row, baseline, 'psnr'))
    if len(groups) < 2:
        return dict(sequences=len(groups), ci95_db=None)
    blocks = [(sum(values), len(values)) for _, values in sorted(groups.items())]
    rng = Random(1203)
    estimates = []
    for _ in range(10000):
        draw = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(value for value, _ in draw) / sum(count for _, count in draw))
    cuts = quantiles(estimates, n=40, method='inclusive')
    return dict(sequences=len(groups), ci95_db=[cuts[0], cuts[-1]])


def paired(rows, real, zero):
    conditions = (real, zero, *(f'{condition}_{mode}' for mode in MODES for condition in (real, zero)))
    summary = means(list(rows.values()), conditions)
    change = {mode: {condition: summary[f'{condition}_{mode}']['psnr'] - summary[condition]['psnr']
                     for condition in (real, zero)} for mode in MODES}
    uncertainty = {mode: sequence_interval(rows, real, f'{real}_{mode}') for mode in MODES}
    uncertainty['entropy_vs_activity'] = sequence_interval(rows, f'{real}_activity', f'{real}_entropy')
    return dict(queries=len(rows), means=summary, psnr_delta=change, paired_real_psnr=uncertainty)


def verify_short(work, results, phase, wide_hash, resolution=224):
    holding = phase == 'holdout'
    smoke = phase == 'smoke'
    short = work / 'short'
    config = read_json(short / 'config.json')
    if (config['steps'] or not config['leaf_allocation_study'] or not config['known_source_intrinsics']
            or bool(config.get('validation_only')) == holding
            or config['head'] != 'octree_pixel_visibility_only' or config.get('image_size',224)!=resolution):
        raise ValueError('Expected the frozen visibility head and pre-registered short protocol')
    checked = hashes(work / 'short.sha256')
    base = Path(config['init_head'])
    if checked[f'{base.parent.name}/{base.name}'] != wide_hash:
        raise ValueError('Short and wide Gaussian scene weights differ')
    for domain in ('dsec_temporal_cameras', 'eventscape_rgbd_cameras'):
        file = results / 'source_view_supervision/camera_manifests' / domain / ('test.json' if holding else 'val.json')
        if checked[f'{domain}/{file.name}'] != digest(file):
            raise ValueError(f'{domain}: camera segmentation changed')

    report = {}
    for domain, expected in (('dsec', 1 if smoke else 21 if holding else 27),
                             ('eventscape', 1 if smoke else 463 if holding else 117)):
        filename = f'val_test_{domain}.json' if holding else 'val_000000.json'
        folder = 'visibility_fusion/test_visibility' if holding else 'warm_geometry_interpolation/original'
        subset = lambda rows: [row for row in rows if row['sequence'].startswith('Town') == (domain == 'eventscape')]
        reference_file = results / folder / filename
        if resolution == 504:
            reference_file = results / 'nvs_resolution_1207/final/visibility_train/val_012000.json'
        reference = indexed(subset(read_json(reference_file)), 'sequence', 'frame')
        rows = indexed(subset(read_json(short / filename)), 'sequence', 'frame')
        if len(rows) != expected or (rows.keys() - reference.keys() if smoke else rows.keys() != reference.keys()):
            raise ValueError(f'{domain}: unexpected short windows')
        for condition in ('matched', 'zero'):
            check_replay(rows, reference, condition)
        for frame, row in rows.items():
            if row['sources'] != [frame[1], frame[1]+2] or row['target'] != frame[1]+4:
                raise ValueError(f'{frame}: source and target identities changed')
            for mode in MODES:
                for condition in ('matched', 'zero'):
                    arm = f'{condition}_{mode}'
                    if row[f'{arm}_gaussian_count'] != row[f'{condition}_gaussian_count']:
                        raise ValueError(f'{frame}/{arm}: Gaussian budget changed')
                if (row[f'zero_{mode}_leaf_exchanges'] != [0, 0]
                        or abs(row[f'zero_{mode}_psnr'] - row['zero_psnr']) > .002):
                    raise ValueError(f'{frame}/{mode}: zero allocation should reproduce the baseline')
                for metric in ('pixels', 'absrel', 'metric_absrel', 'delta1'):
                    source, candidate = (row.get(f'{arm}_source_depth_{metric}')
                                         for arm in ('matched', f'matched_{mode}'))
                    if source != candidate:
                        raise ValueError(f'{frame}/{mode}: the foreground geometry changed')
        report[domain] = paired(rows, 'matched', 'zero')
        report[domain]['exchanges_mean'] = {
            mode: fmean(sum(row[f'matched_{mode}_leaf_exchanges']) for row in rows.values()) for mode in MODES}
    return report


def verify_wide(work, results, phase, resolution=224):
    report = read_json(work / 'wide.json')
    file = 'warm_geometry_swap/dsec.json' if resolution == 224 else 'nvs_resolution_1207/wide_controls/504_validation.json'
    prior = read_json(results / file)
    camera = results / 'dsec_wide_nvs/cameras.json'
    if (report['weights_sha256'] != prior['weights_sha256']
            or report['camera_manifest_sha256'] != prior['camera_manifest_sha256']
            or report['camera_manifest_sha256'] != digest(camera)):
        raise ValueError('Original wide weights or camera manifest changed')
    holding = phase == 'holdout'
    smoke = phase == 'smoke'
    reference = {frames(row): row for row in prior['results']
                 if (row['sequence'] == 'thun_00_a') == holding}
    rows = {frames(row): row for row in report['results']}
    if (len(rows) != (4 if smoke else 12 if holding else 72) or len(rows) != len(report['results'])
            or (rows.keys() - reference.keys() if smoke else rows.keys() != reference.keys())):
        raise ValueError('Wide frames differ from the fixed cohort')
    scored = {key: row['scores'] for key, row in rows.items()}
    for label in ('epf_predicted', 'epf_zero'):
        check_replay(scored, {key: reference[key]['scores'] for key in scored}, label)
    for key, row in rows.items():
        for mode in MODES:
            zero = row['allocation'][f'epf_zero_{mode}']
            if (zero['exchanges'] != [0, 0]
                    or abs(row['scores'][f'epf_zero_{mode}']['psnr']-row['scores']['epf_zero']['psnr']) > .002):
                raise ValueError(f'{key}/{mode}: zero allocation should reproduce the original')
    groups = {}
    for group in ('all', 'extrapolation'):
        cohort = {key: row for key, row in rows.items() if group == 'all' or key[-1] > 50}
        groups[group] = paired({key: row['scores'] for key, row in cohort.items()}, 'epf_predicted', 'epf_zero')
        groups[group]['exchanges_mean'] = {
            mode: fmean(sum(row['allocation'][f'epf_predicted_{mode}']['exchanges']) for row in cohort.values())
            for mode in MODES}
    return groups, report['weights_sha256'], report['camera_manifest_sha256']


def summarize(work, results, phase, resolution=224):
    if resolution == 504 and phase != 'validation':
        raise ValueError('The archived 504 baseline covers the fixed validation cohort')
    wide, weights, cameras = verify_wide(work, results, phase,resolution)
    short = verify_short(work, results, phase, weights,resolution)
    eligible = (all(row['psnr_delta']['entropy']['matched'] >= -SHORT_PSNR_TOLERANCE for row in short.values())
                and wide['all']['psnr_delta']['entropy']['epf_predicted'] >= WIDE_PSNR_MIN_GAIN
                and wide['extrapolation']['psnr_delta']['entropy']['epf_predicted'] >= 0)
    if phase != 'smoke' and any(
            not any(row['exchanges_mean'][mode] > 0 for row in short.values()) for mode in MODES):
        raise ValueError('Each real-input allocation must update the partition in the fixed cohort')
    return dict(phase=phase, weights_sha256=weights, camera_manifest_sha256=cameras,
                short=short, wide=wide, selected=eligible if phase == 'validation' else False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','validation','holdout'))
    for key in ('work', 'results', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--resolution',type=int,choices=(224,504),default=224)
    args = parser.parse_args()
    result = summarize(args.work, args.results, args.phase,args.resolution)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
