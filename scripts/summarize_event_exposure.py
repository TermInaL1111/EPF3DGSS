"""Verify the frozen scene and pair event-only exposure with the original renders."""

import argparse
import json
from pathlib import Path

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_visibility_fusion import indexed, read_json


def verify_training(work, comparator, phase):
    config = read_json(work / 'config.json')
    steps = 24 if phase == 'smoke' else 12000
    if (config['steps'] != steps or not config['validation_only'] or not config['known_source_intrinsics']
            or not config['exposure_only'] or config['head'] != 'octree_pixel_visibility_only'):
        raise ValueError('Exposure training protocol changed')
    baseline = Path(config['init_head'])
    state = torch.load(baseline, weights_only=True, map_location='cpu')['model']
    hashes = {}
    for step in ((24,) if phase == 'smoke' else (4000, 8000, 12000)):
        path = work / f'step_{step:06d}.pt'
        snapshot = torch.load(path, weights_only=True, map_location='cpu')
        if (snapshot['step'] != step or snapshot['model'].keys() != state.keys()
                or any(not torch.equal(value, snapshot['model'][name]) for name, value in state.items())
                or set(snapshot['gaussian_exposure']) != {'readout.0.weight', 'readout.0.bias',
                                                          'readout.2.weight', 'readout.2.bias'}):
            raise ValueError(f'Frozen scene or exposure tensors changed at step {step}')
        hashes[str(step)] = digest(path)
    rows = [json.loads(line) for line in (work / 'train.jsonl').read_text().splitlines()]
    with comparator.open() as stream:
        control = [json.loads(next(stream)) for _ in range(steps)]
    schedule = lambda records: [(row['step'], row['sequence'], row['frame']) for row in records]
    if ([row['step'] for row in rows] != list(range(1, steps + 1)) or schedule(rows) != schedule(control)
            or not any(row['parameter_grad_norms']['readout.2.weight'] > 0 for row in rows[:2])):
        raise ValueError('Exposure and color-control schedule or gradients changed')
    return dict(original=digest(baseline), weights=hashes, seconds=rows[-1]['elapsed_seconds'])


def short_report(candidate, baseline, expected):
    if candidate.keys() != baseline.keys() or len(candidate) != expected:
        raise ValueError('Short query IDs changed')
    for key, row in candidate.items():
        if (row['sources'] != [key[1], key[1]+2] or row['target'] != key[1]+4
                or any(row[f'{mode}_gaussian_count'] != baseline[key][f'{mode}_gaussian_count']
                       for mode in ('matched', 'zero'))):
            raise ValueError(f'{key}: query or Gaussian count changed')
        for field in ('pixels', 'absrel', 'metric_absrel', 'delta1'):
            name = f'matched_source_depth_{field}'
            if name in baseline[key] and abs(row[name] - baseline[key][name]) > 1e-5:
                raise ValueError(f'{key}: source depth changed')


def wide_report(candidate, baseline, graph_hash, weight_hash):
    report = read_json(candidate)
    rows = {frames(row): row for row in report['results']}
    if (rows.keys() != baseline.keys() or len(rows) != len(report['results'])
            or report['camera_manifest_sha256'] != graph_hash or report['weights_sha256'] != weight_hash):
        raise ValueError('Long query IDs, cameras or weights changed')
    for key, row in rows.items():
        if row['depth_scored_pixels'] != baseline[key]['depth_scored_pixels']:
            raise ValueError(f'{key}: long depth support changed')
        metrics = baseline[key]['metric_geometry']['epf_predicted']
        if any(abs(value - row['metric_geometry']['epf_predicted'][field]) > 2e-4
               for field, value in metrics.items()):
            raise ValueError(f'{key}: exposure changed long geometry')
    return rows


def summarize(work, results, comparator, phase):
    smoke = phase == 'smoke'
    audit = verify_training(work / phase, comparator, phase)
    step = '24' if smoke else '12000'
    original = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                       'sequence', 'frame')
    initial = indexed(read_json(work / phase / 'val_000000.json'), 'sequence', 'frame')
    short = indexed(read_json(work / phase / f'val_{int(step):06}.json'), 'sequence', 'frame')
    if initial.keys() - original.keys():
        raise ValueError('Expected the original validation cohort')
    base_short = {key: original[key] for key in initial}
    short_report(initial, base_short, 2 if smoke else 144)
    short_report(short, initial, 2 if smoke else 144)
    for key, row in initial.items():
        if any(abs(row[f'{mode}_psnr'] - original[key][f'{mode}_psnr']) > .002
               for mode in ('matched', 'zero')):
            raise ValueError(f'{key}: zero initialization does not reproduce the original rendering')
    camera_path = results / 'dsec_wide_nvs/cameras.json'
    cameras = read_json(camera_path)
    wide_reference = read_json(results / 'warm_geometry_swap/dsec.json')
    reference = {frames(row): row for row in wide_reference['results']
                 if cameras['sequences'][row['sequence']]['used_as_validation']}
    wide_path = work / phase / 'wide.json'
    wide_sha = digest(camera_path)
    if smoke:
        keys = {frames(row) for row in read_json(wide_path)['results']}
        if len(keys) != 4 or not keys <= reference.keys():
            raise ValueError('Expected four Zurich validation queries')
        reference = {key: reference[key] for key in keys}
        reload = indexed(read_json(work / 'reload/val_000000.json'), 'sequence', 'frame')
        short_report(reload, short, 2)
        if any(abs(row[f'{mode}_psnr'] - short[key][f'{mode}_psnr']) > .002
               for key, row in reload.items() for mode in ('matched', 'zero')):
            raise ValueError('Reloaded exposure changed short PSNR')
    wide = wide_report(wide_path, reference, wide_sha, audit['weights'][step])
    if smoke:
        return dict(phase=phase, training=audit, short_queries=len(short), wide_queries=len(wide))

    metrics = {name: dict(
        short={domain: short_metrics([row for (seq, _), row in short_rows.items()
                                      if seq.startswith('Town') == (domain == 'eventscape')]) for domain in DOMAINS},
        wide={group: wide_metrics([row for key, row in wide_rows.items() if group == 'all' or key[-1] > 50])
              for group in ('all', 'extrapolation')})
        for name, short_rows, wide_rows in (('original', base_short, reference), ('exposure', short, wide))}
    short_delta = {domain: metrics['exposure']['short'][domain]['nvs']['matched']['psnr'] -
                   metrics['original']['short'][domain]['nvs']['matched']['psnr'] for domain in DOMAINS}
    wide_delta = {group: metrics['exposure']['wide'][group]['nvs']['epf_predicted']['psnr'] -
                  metrics['original']['wide'][group]['nvs']['epf_predicted']['psnr']
                  for group in ('all', 'extrapolation')}
    selected = (all(value >= -SHORT_PSNR_TOLERANCE for value in short_delta.values())
                and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
    return dict(phase=phase, training=audit, metrics=metrics, short_psnr_delta=short_delta,
                wide_psnr_delta=wide_delta, selected=selected, cameras_sha256=wide_sha)


def summarize_holdout(work, results):
    selection_path = work / 'selection.json'
    selection = read_json(selection_path)
    if not selection['selected']:
        raise ValueError('Exposure did not pass the fixed validation gate')
    short = {}
    for domain, count in (('dsec', 21), ('eventscape', 463)):
        name = f'val_test_{domain}.json'
        original = indexed(read_json(work / 'original_holdout' / name), 'sequence', 'frame')
        expected = indexed(read_json(results / 'visibility_fusion/test_visibility' / name), 'sequence', 'frame')
        candidate = indexed(read_json(work / 'exposure_holdout' / name), 'sequence', 'frame')
        short_report(original, expected, count)
        short_report(candidate, original, count)
        short[domain] = dict(original=short_metrics(list(original.values())),
                             exposure=short_metrics(list(candidate.values())))
    reference = {frames(row): row for row in read_json(results / 'warm_geometry_swap/dsec.json')['results']
                 if row['sequence'] == 'thun_00_a'}
    if len(reference) != 12:
        raise ValueError('Expected twelve Thun long-range holdout queries')
    wide = {}
    for name, weights in (('original', selection['training']['original']),
                          ('exposure', selection['training']['weights']['12000'])):
        folder = work / f'{name}_holdout'
        config = read_json(folder / 'config.json')
        if config['steps'] or config.get('validation_only') or digest(Path(config['init_head'])) != weights:
            raise ValueError(f'{name}: held-out exposure model or config changed')
        rows = wide_report(folder / 'wide.json', reference, selection['cameras_sha256'], weights)
        wide[name] = wide_metrics(list(rows.values()))
    return dict(selection_sha256=digest(selection_path), short=short, wide=wide)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'train', 'holdout'))
    for name in ('work', 'results', 'comparator', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = (summarize_holdout(args.work, args.results) if args.phase == 'holdout'
              else summarize(args.work, args.results, args.comparator, args.phase))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
