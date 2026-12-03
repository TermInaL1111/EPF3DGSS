"""Verify frozen readouts, fixed cohorts and the feature-only validation gate."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_dvlt_feature_swap import hashes
from summarize_visibility_fusion import indexed, read_json, score


HEAD = 'octree_pixel_visibility_feature_readout'
PREFIX = 'gs_head.feature_residual.'


def checkpoints(run, phase):
    config = read_json(run / 'config.json')
    smoke = phase == 'smoke'
    steps = 24 if smoke else 12000
    if (config['steps'] != steps or config['head'] != HEAD or not config['feature_readout_only']
            or not config['validation_only'] or not config['known_source_intrinsics']):
        raise ValueError('Unexpected feature-only training protocol')
    original_path = Path(config['init_head'])
    original = torch.load(original_path, weights_only=True, map_location='cpu')['model']
    archives = {}
    for step in ((steps,) if smoke else (4000, 8000, 12000)):
        path = run / f'step_{step:06}.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        weights = state['model']
        residuals = {k for k in weights if k.startswith(PREFIX)}
        if (state['head'] != HEAD or state['step'] != step or weights.keys() - residuals != original.keys()
                or any(not torch.equal(tensor, weights[k]) for k, tensor in original.items())
                or {int(k.removeprefix(PREFIX).split('.')[0]) for k in residuals} != set(range(4))):
            raise ValueError(f'Feature tap layout or frozen weights differ at {step}')
        archives[str(step)] = digest(path)
    rows = [json.loads(line) for line in (run / 'train.jsonl').read_text().splitlines()]
    if [row['step'] for row in rows] != list(range(1, steps + 1)):
        raise ValueError('Feature training steps missing')
    grads = {int(key.removeprefix(PREFIX).split('.')[0]) for row in rows[:2]
             for key, norm in row['parameter_grad_norms'].items() if key.startswith(PREFIX) and norm > 0}
    if grads != set(range(4)):
        raise ValueError('Each feature tap should receive a gradient')
    return dict(original=digest(original_path), snapshots=archives, elapsed_seconds=rows[-1]['elapsed_seconds']), rows


def run_summary(work, results, adapters, phase):
    run = work / ('smoke' if phase == 'smoke' else 'train')
    audit, trained = checkpoints(run, phase)
    steps = len(trained)
    comparator = 'subpixel_train' if phase == 'smoke' else 'control_train'
    controls = adapters / comparator / 'train.jsonl'
    if controls.is_file():
        control_steps = [json.loads(line) for line in controls.read_text().splitlines()[:steps]]
        order = lambda rows: [(row['step'], row['sequence'], row['frame']) for row in rows]
        if order(control_steps) != order(trained):
            raise ValueError('Feature readout and same-budget comparator train schedules differ')
    elif phase != 'smoke':
        raise ValueError('Matched color control is missing')
    for path, checksum in hashes(work / f'{run.name}.cameras.sha256').items():
        if digest(results / 'source_view_supervision/camera_manifests' / path) != checksum:
            raise ValueError(f'Temporal camera manifest drift: {path}')

    short_manifest = read_json(results / 'warm_geometry_interpolation/original/val_000000.json')
    short_ref = indexed(short_manifest, 'sequence', 'frame')
    short = indexed(read_json(run / f'val_{steps:06}.json'), 'sequence', 'frame')
    initial = indexed(read_json(run / 'val_000000.json'), 'sequence', 'frame')
    if short.keys() != initial.keys() or (short.keys() - short_ref.keys() if phase == 'smoke' else
                                           short.keys() != short_ref.keys()):
        raise ValueError('Short validation query IDs changed')
    for key, row in short.items():
        for mode in ('matched', 'zero'):
            if (row[f'{mode}_gaussian_count'] != short_ref[key][f'{mode}_gaussian_count']
                    or abs(score(initial[key], mode, 'psnr') - score(short_ref[key], mode, 'psnr')) > .002):
                raise ValueError(f'{key}: Gaussian membership count or baseline PSNR changed')
        for field in ('pixels', 'absrel', 'metric_absrel', 'delta1'):
            column = f'matched_source_depth_{field}'
            if row.get(column) != initial[key].get(column):
                raise ValueError(f'{key}: feature readout changed a source depth measurement')
    if phase == 'smoke':
        replay = indexed(read_json(work / 'reload/val_000000.json'), 'sequence', 'frame')
        if replay.keys() != short.keys() or any(
                abs(score(row, mode, 'psnr') - score(replay[key], mode, 'psnr')) > .002
                for key, row in short.items() for mode in ('matched', 'zero')):
            raise ValueError('Reloaded feature checkpoint differs from the trained render')

    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    camera_path = results / 'dsec_wide_nvs/cameras.json'
    camera = read_json(camera_path)
    wide_ref = {frames(row): row for row in prior['results']
                if camera['sequences'][row['sequence']]['used_as_validation']}
    wide = read_json(run / f'wide_{phase}.json')
    wide_rows = {frames(row): row for row in wide['results']}
    expected_wide = (wide_rows.keys() <= wide_ref.keys() and len(wide_rows) == 4 if phase == 'smoke'
                     else wide_rows.keys() == wide_ref.keys() and len(wide_rows) == 72)
    if (not expected_wide or len(wide['results']) != len(wide_rows)
            or wide['camera_manifest_sha256'] != digest(camera_path)
            or wide['weights_sha256'] != audit['snapshots'][str(steps)]
            or audit['original'] != prior['weights_sha256']):
        raise ValueError('Long evaluation frame identities, cameras or checkpoint changed')
    for key, row in wide_rows.items():
        if row['depth_scored_pixels'] != wide_ref[key]['depth_scored_pixels']:
            raise ValueError(f'{key}: long depth pixels changed')
        reference = wide_ref[key]['metric_geometry']['epf_predicted']
        current = row['metric_geometry']['epf_predicted']
        if any(abs(value-current[metric]) > 2e-4 for metric,value in reference.items()):
            raise ValueError(f'{key}: long source geometry changed')
        if set(row['feature_readout_audit']) != {'epf_predicted', 'epf_zero'}:
            raise ValueError(f'{key}: missing exact geometry checks for both event conditions')
    if phase == 'smoke':
        return dict(phase=phase, audit=audit, short_queries=len(short), wide_queries=len(wide_rows),
                    max_center_difference_m=max(check['centers_max_abs_delta_m'] for row in wide_rows.values()
                                                for check in row['feature_readout_audit'].values()))

    report = {'original': {}, 'feature_readout': {}}
    short_delta, wide_delta = {}, {}
    for arm, short_set, wide_set in (('original', short_ref, wide_ref), ('feature_readout', short, wide_rows)):
        report[arm]['short'] = {domain: short_metrics([row for (seq, _), row in short_set.items()
                                                       if seq.startswith('Town') == (domain == 'eventscape')])
                                for domain in DOMAINS}
        report[arm]['wide'] = {group: wide_metrics([row for key, row in wide_set.items()
                                                   if group == 'all' or key[-1] > 50])
                               for group in ('all', 'extrapolation')}
    control = indexed(read_json(adapters / 'control_train/val_012000.json'), 'sequence', 'frame')
    color_wide = read_json(adapters / 'control_train/wide_validation.json')
    color_wide_rows = {frames(row): row for row in color_wide['results']}
    if (control.keys() != short.keys() or color_wide_rows.keys() != wide_rows.keys()
            or len(color_wide['results']) != len(color_wide_rows)
            or color_wide['camera_manifest_sha256'] != wide['camera_manifest_sha256']
            or color_wide['weights_sha256'] != digest(adapters / 'control_train/step_012000.pt')):
        raise ValueError('The color-only control used different validation windows or checkpoint')
    color_delta = {}
    wide_color_delta = {}
    for domain in DOMAINS:
        base, model = (report[arm]['short'][domain]['nvs']['matched']['psnr']
                       for arm in ('original', 'feature_readout'))
        short_delta[domain] = model - base
        color_delta[domain] = model - fmean(control[key]['matched_psnr'] for key in control
                                            if key[0].startswith('Town') == (domain == 'eventscape'))
    for group in ('all', 'extrapolation'):
        base, model = (report[arm]['wide'][group]['nvs']['epf_predicted']['psnr']
                       for arm in ('original', 'feature_readout'))
        wide_delta[group] = model - base
        wide_color_delta[group] = model - fmean(
            row['scores']['epf_predicted']['psnr'] for key, row in color_wide_rows.items()
            if group == 'all' or key[-1] > 50)
    passes = (all(value >= -SHORT_PSNR_TOLERANCE for value in short_delta.values())
              and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
    return dict(phase=phase, audit=audit, metrics=report, short_psnr_delta=short_delta,
                short_psnr_delta_vs_color=color_delta, wide_psnr_delta=wide_delta,
                wide_psnr_delta_vs_color=wide_color_delta,
                camera_sha256=wide['camera_manifest_sha256'], selected=passes)


def held_out(work, results):
    selection_file = work / 'selection.json'
    selection = read_json(selection_file)
    if selection['selected'] is not True:
        raise ValueError('Held-out feature evaluation requires a passing validation selection')
    historical = results / 'visibility_fusion/test_visibility'
    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    thun = {frames(row): row for row in prior['results'] if row['sequence'] == 'thun_00_a'}
    paired = {}
    short_original = {}
    for arm in ('original', 'feature_readout'):
        folder = work / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        feature_variant = arm == 'feature_readout'
        expected = selection['audit']['snapshots']['12000'] if feature_variant else selection['audit']['original']
        if (config['steps'] or config.get('validation_only') or not config['known_source_intrinsics']
                or digest(Path(config['init_head'])) != expected):
            raise ValueError(f'{arm}: held-out short readout does not match selection')
        short = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            name = f'val_test_{domain}.json'
            stored = indexed(read_json(historical / name), 'sequence', 'frame')
            rows = indexed(read_json(folder / name), 'sequence', 'frame')
            if len(rows) != count or rows.keys() != stored.keys():
                raise ValueError(f'{arm}/{domain}: held-out short query identities changed')
            for key, row in rows.items():
                if row['sources'] != [key[1], key[1] + 2] or row['target'] != key[1] + 4:
                    raise ValueError(f'{arm}/{key}: held-out source or target changed')
                geometry = {field: row[field] for field in row if field.startswith('matched_source_depth_')
                            or field.endswith('_gaussian_count')}
                if feature_variant and geometry != short_original[key]:
                    raise ValueError(f'{arm}/{key}: held-out geometry changed')
                if not feature_variant:
                    short_original[key] = geometry
            short[domain] = short_metrics(list(rows.values()))
        wide_report = read_json(folder / 'wide_holdout.json')
        wide = {frames(row): row for row in wide_report['results']}
        if (wide.keys() != thun.keys() or len(wide_report['results']) != 12
                or wide_report['camera_manifest_sha256'] != selection['camera_sha256']
                or wide_report['weights_sha256'] != expected):
            raise ValueError(f'{arm}: held-out long evaluation changed')
        if feature_variant and any(
                set(row['feature_readout_audit']) != {'epf_predicted', 'epf_zero'} for row in wide.values()):
            raise ValueError('The held-out feature model must pass real/zero geometry audits')
        paired[arm] = dict(short=short, wide=wide_metrics(list(wide.values())))
    return dict(phase='holdout', selection_sha256=digest(selection_file), metrics=paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'results', 'adapters', 'output'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    result = (held_out(args.work, args.results) if args.holdout else
              run_summary(args.work, args.results, args.adapters, 'smoke' if args.smoke else 'validation'))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
