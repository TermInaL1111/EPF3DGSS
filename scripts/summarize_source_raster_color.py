"""Audit paired source-raster training, frozen geometry, and the original gate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_event_exposure import short_report, wide_report
from summarize_visibility_fusion import indexed, read_json


PREFIX = 'gs_head.source_raster.'
HEAD = 'octree_pixel_visibility_source_raster'


def training(folder, arm, steps, milestone=None):
    config = read_json(folder / 'config.json')
    if (config['steps'] != steps or config['head'] != HEAD or not config['source_raster_only']
            or not config['validation_only'] or not config['known_source_intrinsics']
            or config.get('source_raster_weight', 0) != (.5 if arm == 'aligned' else 0)):
        raise ValueError(f'{arm}: training settings changed')
    original = Path(config['init_head'])
    base = torch.load(original, weights_only=True, map_location='cpu')['model']
    weights = {}
    checkpoints = (milestone,) if milestone is not None else ((24,) if steps == 24 else (4000, 8000, 12000))
    for step in checkpoints:
        path = folder / f'step_{step:06d}.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        added = {key for key in state['model'] if key.startswith(PREFIX)}
        if (state['step'] != step or state['head'] != HEAD or len(added) != 6
                or state['model'].keys() - added != base.keys()
                or any(not torch.equal(value, state['model'][key]) for key, value in base.items())):
            raise ValueError(f'{arm}/{step}: frozen parameters or checkpoint changed')
        weights[str(step)] = digest(path)
    lines = (folder / 'train.jsonl').read_text().splitlines()
    if milestone is not None:
        lines = lines[:milestone]
    rows = [json.loads(line) for line in lines]
    if ([row['step'] for row in rows] != list(range(1, (milestone or steps) + 1))
            or not any(row['parameter_grad_norms'][PREFIX + 'residual.weight'] > 0 for row in rows[:2])):
        raise ValueError(f'{arm}: missing updates or gradient')
    support = {}
    if arm == 'aligned':
        for domain in DOMAINS:
            counts = [row['aligned_source_pixels'] for row in rows
                      if row['sequence'].startswith('Town') == (domain == 'eventscape')]
            if not counts or max(counts) <= 0:
                raise ValueError(f'{domain}: missing aligned source supervision')
            support[domain] = dict(minimum=min(counts), median=median(counts), maximum=max(counts))
    shared_config = {key: value for key, value in config.items() if key not in ('out', 'source_raster_weight')}
    order = [(row['step'], row['sequence'], row['frame']) for row in rows]
    return dict(original=digest(original), weights=weights, elapsed_seconds=rows[-1]['elapsed_seconds'],
                aligned_source_pixels=support), shared_config, order


def audit_milestone(work, step):
    audits = {}
    previous = None
    for arm in ('query', 'aligned'):
        report, config, order = training(work / f'{arm}_train', arm, 12000, milestone=step)
        current = (report['original'], config, order)
        if previous is not None and previous != current:
            raise ValueError('The paired training prefixes differ in initialization, configuration or sampling')
        audits[arm] = report
        previous = current
    return dict(step=step, shared_order_sha256=sha256(json.dumps(order).encode()).hexdigest(), arms=audits)


def summarize(work, results, phase):
    smoke = phase == 'smoke'
    steps = 24 if smoke else 12000
    reference_short = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                              'sequence', 'frame')
    camera_path = results / 'dsec_wide_nvs/cameras.json'
    camera_hash = digest(camera_path)
    validation_names = {name for name, row in read_json(camera_path)['sequences'].items()
                        if row['used_as_validation']}
    base_wide = read_json(results / 'warm_geometry_swap/dsec.json')
    reference_wide = {frames(row): row for row in base_wide['results'] if row['sequence'] in validation_names}
    audits, short, wide = {}, {}, {}
    previous = None
    for arm in ('query', 'aligned'):
        folder = work / f'{arm}_{phase}'
        audit, config, order = training(folder, arm, steps)
        if (previous is not None and previous != (config, order)) or audit['original'] != base_wide['weights_sha256']:
            raise ValueError('The paired arms do not share initialization, configuration and sampling')
        previous = config, order
        audits[arm] = audit
        initial = indexed(read_json(folder / 'val_000000.json'), 'sequence', 'frame')
        short[arm] = indexed(read_json(folder / f'val_{steps:06d}.json'), 'sequence', 'frame')
        expected = ({key: reference_short[key] for key in initial} if smoke else reference_short)
        short_report(initial, expected, 2 if smoke else 144)
        short_report(short[arm], initial, 2 if smoke else 144)
        if any(abs(row[f'{mode}_psnr'] - expected[key][f'{mode}_psnr']) > .002
               for key, row in initial.items() for mode in ('matched', 'zero')):
            raise ValueError(f'{arm}: zero initialization changed original rendering')
        if smoke:
            reload = indexed(read_json(work / f'{arm}_reload/val_000000.json'), 'sequence', 'frame')
            short_report(reload, short[arm], 2)
            if any(abs(row[f'{mode}_psnr'] - short[arm][key][f'{mode}_psnr']) > .002
                   for key, row in reload.items() for mode in ('matched', 'zero')):
                raise ValueError(f'{arm}: restored rendering changed')
        universe = reference_wide
        if smoke:
            keys = {frames(row) for row in read_json(folder / 'wide.json')['results']}
            if len(keys) != 4 or not keys <= universe.keys():
                raise ValueError('Expected four Zurich long queries in the smoke test')
            universe = {key: universe[key] for key in keys}
        wide[arm] = wide_report(folder / 'wide.json', universe, camera_hash, audit['weights'][str(steps)])
    if short['query'].keys() != short['aligned'].keys() or wide['query'].keys() != wide['aligned'].keys():
        raise ValueError('The arms use different evaluation queries')
    report = dict(phase=phase, audits=audits, short_queries=len(short['query']), wide_queries=len(wide['query']))
    if smoke:
        return report
    short['original'], wide['original'] = reference_short, reference_wide
    scores = {
        arm: dict(short={domain: short_metrics([row for (seq, _), row in short[arm].items()
                                                if seq.startswith('Town') == (domain == 'eventscape')])
                         for domain in DOMAINS},
                  wide={group: wide_metrics([row for key, row in wide[arm].items()
                                              if group == 'all' or key[-1] > 50])
                        for group in ('all', 'extrapolation')})
        for arm in short
    }
    gates = {}
    for arm, controls in (('query', ('original',)), ('aligned', ('original', 'query'))):
        short_delta = {domain: row['nvs']['matched']['psnr']
                       - max(scores[control]['short'][domain]['nvs']['matched']['psnr'] for control in controls)
                       for domain, row in scores[arm]['short'].items()}
        wide_delta = {group: row['nvs']['epf_predicted']['psnr']
                      - max(scores[control]['wide'][group]['nvs']['epf_predicted']['psnr'] for control in controls)
                      for group, row in scores[arm]['wide'].items()}
        gates[arm] = dict(short_delta=short_delta, wide_delta=wide_delta,
                          selected=all(value >= -SHORT_PSNR_TOLERANCE for value in short_delta.values())
                          and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
    return report | dict(metrics=scores, gates=gates, camera_sha256=camera_hash)


def holdout(work, results):
    selection_path = work / 'selection.json'
    selection = read_json(selection_path)
    selected = [arm for arm, row in selection['gates'].items() if row['selected']]
    if not selected:
        raise ValueError('No source raster model passed validation')
    wide_reference = {frames(row): row for row in read_json(results / 'warm_geometry_swap/dsec.json')['results']
                      if row['sequence'] == 'thun_00_a'}
    if len(wide_reference) != 12:
        raise ValueError('Expected the twelve locked Thun queries')
    locked = {
        domain: indexed(read_json(results / 'visibility_fusion/test_visibility' / f'val_test_{domain}.json'),
                        'sequence', 'frame') for domain in DOMAINS
    }
    original_short, metrics = {}, {}
    for arm in ('original', *selected):
        folder = work / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        audited = selection['audits']
        expected = audited['query']['original'] if arm == 'original' else audited[arm]['weights']['12000']
        if (config.get('validation_only') or config['steps'] or not config['known_source_intrinsics']
                or digest(Path(config['init_head'])) != expected):
            raise ValueError(f'{arm}: held-out configuration or checkpoint changed')
        short = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            rows = indexed(read_json(folder / f'val_test_{domain}.json'), 'sequence', 'frame')
            short_report(rows, locked[domain] if arm == 'original' else original_short[domain], count)
            if arm == 'original':
                original_short[domain] = rows
            short[domain] = short_metrics(list(rows.values()))
        wide = wide_report(folder / 'wide.json', wide_reference, selection['camera_sha256'], expected)
        metrics[arm] = dict(short=short, wide={
            group: wide_metrics([row for key, row in wide.items() if group == 'all' or key[-1] > 50])
            for group in ('all', 'extrapolation')
        })
    return dict(selected=selected, selection_sha256=digest(selection_path), metrics=metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'train', 'holdout', 'milestone'))
    for name in ('work', 'results', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--step', type=int, choices=(4000, 8000, 12000))
    args = parser.parse_args()
    if args.phase == 'milestone':
        if args.step is None:
            parser.error('Milestone audit requires --step')
        report = audit_milestone(args.work, args.step)
    elif args.phase == 'holdout':
        report = holdout(args.work, args.results)
    else:
        report = summarize(args.work, args.results, args.phase)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
