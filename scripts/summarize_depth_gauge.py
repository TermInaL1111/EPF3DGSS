"""Audit paired depth-readout training and select on the fixed validation windows."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_dvlt_feature_swap import hashes
from summarize_gaussian_adapters import means
from summarize_visibility_fusion import indexed, read_json, score


DOMAINS = ('dsec', 'eventscape')
ARMS = ('shape', 'scale')
DEPTH_FIELDS = ('absrel', 'delta1', 'metric_absrel')
DEPTH_TOLERANCE = 1e-5


def frames(row):
    return row['sequence'], tuple(row['sources']), row['target'], row['target_offset']


def training_order(run, phase):
    steps = 24 if phase == 'smoke' else 12000
    checkpoint_steps = (steps,) if phase == 'smoke' else (4000, 8000, 12000)
    config = read_json(run / 'config.json')
    arm = config['depth_gauge_training']
    if config['steps'] != steps or not config['validation_only'] or not config['known_source_intrinsics']:
        raise ValueError('Unexpected training budget or protocol')
    base = Path(config['init_head'])
    expected = torch.load(base, map_location='cpu', weights_only=True)
    base_hash = digest(base)
    snapshots = {}
    for step in checkpoint_steps:
        path = run / f'step_{step:06}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        gauge = checkpoint['depth_gauge']
        if (checkpoint['step'] != step or checkpoint['head'] != expected['head']
                or set(checkpoint['model']) != set(expected['model'])
                or any(not torch.equal(tensor, checkpoint['model'][key]) for key, tensor in expected['model'].items())
                or gauge['base_sha256'] != base_hash or gauge['arm'] != arm):
            raise ValueError(f'{arm}/{step}: frozen scene or adapter identity changed')
        snapshots[str(step)] = digest(path)
    rows = [json.loads(line) for line in (run / 'train.jsonl').read_text().splitlines()]
    schedule = [(row['step'], row['sequence'], row['frame'], row['depth_pixels']) for row in rows]
    if ([row[0] for row in schedule] != list(range(1, steps + 1))
            or not any(row['depth_pixels'] > 0 and row['grad_norm'] > 0 for row in rows[:24])):
        raise ValueError(f'{arm}: invalid training schedule or no supervised gradient')
    return dict(schedule=schedule, weights=snapshots, base_hash=base_hash,
                supervised=sum(row['depth_pixels'] > 0 for row in rows), elapsed_seconds=rows[-1]['elapsed_seconds'])


def short_metrics(rows):
    labelled = [row for row in rows if row['matched_source_depth_pixels']]
    depth = {metric: fmean(row[f'matched_source_depth_{metric}'] for row in labelled) for metric in DEPTH_FIELDS}
    return dict(queries=len(rows), labelled_windows=len(labelled), depth=depth, nvs=means(rows, ('matched', 'zero')))


def wide_metrics(rows):
    labels = ('epf_predicted', 'epf_zero')
    return dict(queries=len(rows), nvs=means([row['scores'] for row in rows], labels),
                geometry={field: fmean(row['metric_geometry']['epf_predicted'][field] for row in rows)
                          for field in rows[0]['metric_geometry']['epf_predicted']})


def compare(work, results, smoke):
    phase = 'smoke' if smoke else 'train'
    pairs = {arm: training_order(work / f'{arm}_{phase}', phase) for arm in ARMS}
    if pairs['shape']['schedule'] != pairs['scale']['schedule']:
        raise ValueError('Shape and scale training windows or label support differ')
    if smoke:
        for arm in ARMS:
            direct = indexed(read_json(work / f'{arm}_smoke/val_000024.json'), 'sequence', 'frame')
            restored = indexed(read_json(work / f'{arm}_reload/val_000000.json'), 'sequence', 'frame')
            baseline = indexed(read_json(work / f'{arm}_smoke/val_000000.json'), 'sequence', 'frame')
            if direct.keys() != restored.keys() or direct.keys() != baseline.keys():
                raise ValueError('Smoke query identities changed')
            for mode in ('matched', 'zero'):
                if max(abs(score(row, mode, 'psnr') - score(restored[key], mode, 'psnr'))
                       for key, row in direct.items()) > .002:
                    raise ValueError(f'{arm}: reloaded checkpoint render differs')
        return dict(phase=phase, arms={arm: {k: v for k, v in row.items() if k != 'schedule'}
                                       for arm, row in pairs.items()})

    short_ref = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                        'sequence', 'frame')
    camera_file = results / 'dsec_wide_nvs/cameras.json'
    manifest = read_json(camera_file)
    baseline = read_json(results / 'warm_geometry_swap/dsec.json')
    wide_ref = {frames(row): row for row in baseline['results']
                if manifest['sequences'][row['sequence']]['used_as_validation']}
    if len(short_ref) != 144 or len(wide_ref) != 72:
        raise ValueError('The fixed validation counts changed')
    report = {}
    for arm, audited in pairs.items():
        path = work / f'{arm}_train'
        short = indexed(read_json(path / 'val_012000.json'), 'sequence', 'frame')
        initial = indexed(read_json(path / 'val_000000.json'), 'sequence', 'frame')
        wide = read_json(path / 'wide_validation.json')
        wide_rows = {frames(row): row for row in wide['results']}
        if (short.keys() != short_ref.keys() or initial.keys() != short.keys()
                or wide_rows.keys() != wide_ref.keys() or len(wide['results']) != 72
                or wide['weights_sha256'] != audited['weights']['12000']
                or audited['base_hash'] != baseline['weights_sha256']
                or wide['camera_manifest_sha256'] != digest(camera_file)):
            raise ValueError(f'{arm}: checkpoint, common camera or window identity changed')
        for file, checksum in hashes(work / f'{arm}_train.cameras.sha256').items():
            if digest(results / 'source_view_supervision/camera_manifests' / file) != checksum:
                raise ValueError(f'{arm}: short camera manifest changed: {file}')
        for key in short:
            for row in (short[key], initial[key]):
                if (row['sources'] != [key[1], key[1] + 2] or row['target'] != key[1] + 4
                        or row['matched_source_depth_pixels'] != short_ref[key]['matched_source_depth_pixels']):
                    raise ValueError(f'{arm}/{key}: camera IDs or depth support changed')
            if abs(initial[key]['matched_psnr'] - short_ref[key]['matched_psnr']) > .002:
                raise ValueError(f'{arm}/{key}: zero initialization did not replay')
        if any(row['depth_scored_pixels'] != wide_ref[key]['depth_scored_pixels']
               for key, row in wide_rows.items()):
            raise ValueError(f'{arm}: long-window score support changed')
        report[arm] = dict(weights=audited['weights'], supervised_steps=audited['supervised'],
                           elapsed_seconds=audited['elapsed_seconds'],
                           short={domain: short_metrics([row for (seq, _), row in short.items()
                                                         if seq.startswith('Town') == (domain == 'eventscape')])
                                  for domain in DOMAINS},
                           wide={group: wide_metrics([row for key, row in wide_rows.items()
                                                      if group == 'all' or key[-1] > 50])
                                 for group in ('all', 'extrapolation')})
    control = dict(short={domain: short_metrics([row for (seq, _), row in short_ref.items()
                                                if seq.startswith('Town') == (domain == 'eventscape')])
                          for domain in DOMAINS},
                   wide={group: wide_metrics([row for key, row in wide_ref.items() if group == 'all' or key[-1] > 50])
                         for group in ('all', 'extrapolation')})
    for arm, row in report.items():
        preferred = 'absrel' if arm == 'shape' else 'metric_absrel'
        depth = {domain: {metric: row['short'][domain]['depth'][metric] - control['short'][domain]['depth'][metric]
                          for metric in ('absrel', 'metric_absrel')} for domain in DOMAINS}
        short = {domain: row['short'][domain]['nvs']['matched']['psnr']
                 - control['short'][domain]['nvs']['matched']['psnr'] for domain in DOMAINS}
        wide = {group: row['wide'][group]['nvs']['epf_predicted']['psnr']
                - control['wide'][group]['nvs']['epf_predicted']['psnr'] for group in row['wide']}
        passes = (all(value >= -SHORT_PSNR_TOLERANCE for value in short.values())
                  and all(value['absrel'] <= DEPTH_TOLERANCE and value[preferred] <= DEPTH_TOLERANCE
                          for value in depth.values())
                  and any(value[preferred] < -DEPTH_TOLERANCE for value in depth.values())
                  and wide['all'] >= WIDE_PSNR_MIN_GAIN and wide['extrapolation'] >= 0)
        row.update(depth_delta=depth, short_psnr_delta=short, wide_psnr_delta=wide, passes=passes)
    return dict(phase='validation', original=control, original_sha256=baseline['weights_sha256'],
                wide_camera_sha256=baseline['camera_manifest_sha256'], arms=report,
                selected=[arm for arm, row in report.items() if row['passes']])


def held_out(work, results):
    selection_file = work / 'selection.json'
    selection = read_json(selection_file)
    selected = selection['selected']
    if not selected or any(arm not in ARMS for arm in selected):
        raise ValueError('Held-out evaluation requires a validation-selected readout')
    historical = results / 'visibility_fusion/test_visibility'
    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    expected_wide = {frames(row) for row in prior['results'] if row['sequence'] == 'thun_00_a'}
    cohorts = {}
    support = {}
    for arm in ('original', *selected):
        folder = work / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        weights = (selection['original_sha256'] if arm == 'original'
                   else selection['arms'][arm]['weights']['12000'])
        if (config['steps'] or config.get('validation_only') or not config['known_source_intrinsics']
                or digest(Path(config['init_head'])) != weights):
            raise ValueError(f'{arm}: held-out short protocol or weights changed')
        short = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            name = f'val_test_{domain}.json'
            reference = indexed(read_json(historical / name), 'sequence', 'frame')
            rows = indexed(read_json(folder / name), 'sequence', 'frame')
            if rows.keys() != reference.keys() or len(rows) != count:
                raise ValueError(f'{arm}/{domain}: held-out short cohort changed')
            for key, row in rows.items():
                if row['sources'] != [key[1], key[1]+2] or row['target'] != key[1]+4:
                    raise ValueError(f'{arm}/{key}: held-out frames changed')
                pixels = row['matched_source_depth_pixels']
                if arm == 'original':
                    support[key] = pixels
                elif support[key] != pixels:
                    raise ValueError(f'{arm}/{key}: held-out depth support changed')
            short[domain] = short_metrics(list(rows.values()))
        wide = read_json(folder / 'wide_holdout.json')
        if ({frames(row) for row in wide['results']} != expected_wide or len(wide['results']) != 12
                or wide['camera_manifest_sha256'] != selection['wide_camera_sha256']
                or wide['weights_sha256'] != weights):
            raise ValueError(f'{arm}: held-out long protocol or weights changed')
        cohorts[arm] = dict(short=short, wide=wide_metrics(wide['results']))
    return dict(phase='holdout', selected=selected, selection_sha256=digest(selection_file), cohorts=cohorts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    report = held_out(args.work, args.results) if args.holdout else compare(args.work, args.results, args.smoke)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
