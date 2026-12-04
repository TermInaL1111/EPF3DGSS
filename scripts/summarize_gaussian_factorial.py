"""Recompute a fixed-cohort 2×2 Gaussian adapter study and gate its held-out replay."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames
from summarize_gaussian_adapters import means
from summarize_leaf_allocation import sequence_interval
from summarize_visibility_fusion import indexed, read_json, score


ARMS = ('control', 'subpixel', 'multiscale', 'combined')


def factorial_metrics(rows, real, zero):
    if any(rows[arm].keys() != rows['control'].keys() for arm in ARMS):
        raise ValueError('The four composition arms used different queries')
    stats = {arm: means(list(rows[arm].values()), (real, zero)) for arm in ARMS}
    interaction = {}
    for condition in (real, zero):
        effects = {}
        for key in rows['control']:
            base, spatial, freq, combo = (score(rows[arm][key], condition, 'psnr') for arm in ARMS)
            effects[key] = {'null_psnr': 0., 'cross_psnr': combo - spatial - freq + base}
        interaction[condition] = dict(
            psnr_db=fmean(row['cross_psnr'] for row in effects.values()),
            **sequence_interval(effects, 'null', 'cross'))
    return dict(queries=len(rows['control']), arms=stats, psnr_interaction=interaction)


def short_results(work, results, phase, scenes):
    held = phase == 'holdout'
    split_file = 'test.json' if held else 'val.json'
    evaluated = {}
    for domain, count in (('dsec', 21 if held else 1 if phase == 'smoke' else 27),
                          ('eventscape', 463 if held else 1 if phase == 'smoke' else 117)):
        filename = f'val_test_{domain}.json' if held else 'val_000000.json'
        archive = 'visibility_fusion/test_visibility' if held else 'warm_geometry_interpolation/original'
        domain_rows = lambda rows: [row for row in rows if row['sequence'].startswith('Town') == (domain == 'eventscape')]
        expected = indexed(domain_rows(read_json(results / archive / filename)), 'sequence', 'frame')
        rows = {}
        for arm in ARMS:
            folder = work / arm / 'short'
            config = read_json(folder / 'config.json')
            metadata = scenes[arm]
            if (config['steps'] or bool(config.get('validation_only')) == held or not config['known_source_intrinsics']
                    or config['head'] != metadata['head'] or digest(Path(config['init_head'])) != metadata['sha256']):
                raise ValueError(f'{arm}: invalid short fixed-camera scene')
            for field, dataset in (('dsec_temporal_cameras', 'dsec_temporal_cameras'),
                                   ('eventscape_cameras', 'eventscape_rgbd_cameras')):
                installed = Path(config[field]) / split_file
                reference = results / 'source_view_supervision/camera_manifests' / dataset / split_file
                if digest(installed) != digest(reference):
                    raise ValueError(f'{dataset}: the validation or holdout camera manifest changed')
            values = indexed(domain_rows(read_json(folder / filename)), 'sequence', 'frame')
            if (len(values) != count or (values.keys() - expected.keys() if phase == 'smoke'
                                        else values.keys() != expected.keys())):
                raise ValueError(f'{arm}/{domain}: the fixed short cohort changed')
            for key, row in values.items():
                if row['sources'] != [key[1], key[1]+2] or row['target'] != key[1]+4:
                    raise ValueError(f'{arm}/{key}: source or target frames changed')
                if arm != 'control':
                    base = rows['control'][key]
                    metrics = [k for k in row if k.startswith('matched_source_depth_') or k.endswith('_gaussian_count')]
                    if any(row[metric] != base[metric] for metric in metrics):
                        raise ValueError(f'{arm}/{key}: source depth or the Gaussian budget changed')
            rows[arm] = values
        evaluated[domain] = factorial_metrics(rows, 'matched', 'zero')
    return evaluated


def wide_results(work, results, phase, scenes):
    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    camera = results / 'dsec_wide_nvs/cameras.json'
    camera_hash = digest(camera)
    expected = {frames(row) for row in prior['results'] if (row['sequence'] == 'thun_00_a') == (phase == 'holdout')}
    reports = {}
    count = {'holdout': 12, 'smoke': 4, 'validation': 72, 'diagnostic': 72}[phase]
    for arm in ARMS:
        report = read_json(work / arm / 'wide.json')
        rows = {frames(row): row for row in report['results']}
        if (len(rows) != count or len(rows) != len(report['results']) or report['camera_manifest_sha256'] != camera_hash
                or report['weights_sha256'] != scenes[arm]['sha256']
                or (rows.keys() - expected if phase == 'smoke' else rows.keys() != expected)):
            raise ValueError(f'{arm}: wide frame, weight or manifest identity changed')
        if arm != 'control':
            for key, row in rows.items():
                baseline = reports['control'][key]
                if row['depth_scored_pixels'] != baseline['depth_scored_pixels']:
                    raise ValueError(f'{arm}/{key}: wide depth support changed')
                observed = row['metric_geometry']['epf_predicted']
                if any(abs(value - observed[metric]) > .0002 for metric, value in
                       baseline['metric_geometry']['epf_predicted'].items()):
                    raise ValueError(f'{arm}/{key}: wide source geometry changed')
        reports[arm] = rows
    wide = {}
    for group in ('all', 'extrapolation'):
        wide[group] = factorial_metrics(
            {arm: {key: row['scores'] for key, row in group_rows.items() if group == 'all' or key[-1] > 50}
             for arm, group_rows in reports.items()}, 'epf_predicted', 'epf_zero')
    return wide, camera_hash


def gate(short, wide):
    short_deficit = {domain: row['arms']['combined']['matched']['psnr']
                     - max(row['arms'][arm]['matched']['psnr'] for arm in ARMS if arm != 'combined')
                     for domain, row in short.items()}
    wide_gain = {group: row['arms']['combined']['epf_predicted']['psnr']
                 - max(row['arms'][arm]['epf_predicted']['psnr'] for arm in ARMS if arm != 'combined')
                 for group, row in wide.items()}
    passes = (all(value >= -SHORT_PSNR_TOLERANCE for value in short_deficit.values())
              and wide_gain['all'] >= WIDE_PSNR_MIN_GAIN and wide_gain['extrapolation'] >= 0)
    return dict(short_psnr_delta_vs_best_single=short_deficit, wide_psnr_delta_vs_best_single=wide_gain,
                passes=passes)


def summarize(root, results, phase):
    work = root / phase
    validation = root / 'validation'
    scene_source = validation if phase == 'holdout' else work
    manifest = scene_source / 'scenes.json'
    composition = read_json(manifest)
    if composition.get('diagnostic_only', False) != (phase == 'diagnostic'):
        raise ValueError('Diagnostic weights must use the diagnostic phase')
    if not composition['eligible']:
        return dict(phase=phase, selected=False, eligibility=composition)
    if phase == 'holdout' and not read_json(validation / 'comparison.json')['selected']:
        raise ValueError('Held-out composition requires a passing validation report')
    short = short_results(work, results, phase, composition['scenes'])
    wide, cameras = wide_results(work, results, phase, composition['scenes'])
    selected = gate(short, wide) if phase == 'validation' else None
    return dict(phase=phase, short=short, wide=wide, camera_sha256=cameras, composition_sha256=digest(manifest),
                gate=selected, selected=selected['passes'] if selected else False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','diagnostic','validation','holdout'))
    for key in ('root', 'results', 'out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = summarize(args.root, args.results, args.phase)
    with args.out.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
