"""Audit matched adapter training and select on short and long validation views."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_dvlt_feature_swap import hashes
from summarize_visibility_fusion import METRICS, indexed, read_json, score


ARMS = {
    'control': ('octree_pixel_visibility_only', 'gs_head.color_head.'),
    'subpixel': ('octree_pixel_visibility_subpixel', 'gs_head.subpixel.'),
    'multiscale': ('octree_pixel_visibility_multiscale_frequency', 'gs_head.multiscale_frequency.'),
}
RUN_FIELDS = ('head', 'out')
INITIALIZATION_TOLERANCE = .002


def audit_training(root, phase, results):
    smoke = phase == 'smoke'
    steps = 24 if smoke else 12000
    snapshots = (24,) if smoke else (4000, 8000, 12000)
    base = None
    schedule, config_reference, short_reference = None, None, None
    arms = {}
    for arm, (head, prefix) in ARMS.items():
        run = root / f'{arm}_{phase}'
        config = read_json(run / 'config.json')
        if config['steps'] != steps or not config['validation_only'] or not config['known_source_intrinsics']:
            raise ValueError(f'{arm}: unexpected training length or camera protocol')
        if not config['gaussian_adapter_only'] or config['head'] != head:
            raise ValueError(f'{arm}: unexpected trainable path')
        comparable = {key: value for key, value in config.items() if key not in RUN_FIELDS}
        if config_reference is None:
            config_reference = comparable
            base = torch.load(config['init_head'], map_location='cpu', weights_only=True)['model']
        elif comparable != config_reference:
            raise ValueError(f'{arm}: training configuration changed')
        chain = [json.loads(line) for line in (run/'train.jsonl').read_text().splitlines()]
        order = [(row['step'], row['sequence'], row['frame']) for row in chain]
        if [row[0] for row in order] != list(range(1, steps + 1)) or (schedule is not None and schedule != order):
            raise ValueError(f'{arm}: training window order changed')
        schedule = order
        if not any(value > 0 for row in chain[:2] for key, value in row['parameter_grad_norms'].items()
                   if key.startswith(prefix)):
            raise ValueError(f'{arm}: intended adapter received no gradient')
        weight_hashes = {}
        for step in snapshots:
            path = run / f'step_{step:06}.pt'
            weight_hashes[str(step)] = digest(path)
            state = torch.load(path, map_location='cpu', weights_only=True)
            weights = state['model']
            trainable = ('gs_head.color_head.', prefix)
            if (state['step'] != step or state['head'] != head or set(base) - set(weights)
                    or any(not key.startswith(prefix) for key in set(weights) - set(base))
                    or any(not torch.equal(value, weights[key]) for key, value in base.items()
                           if not key.startswith(trainable))):
                raise ValueError(f'{arm}/{step}: frozen checkpoint changed')
        start = indexed(read_json(run / 'val_000000.json'), 'sequence', 'frame')
        finish = indexed(read_json(run / f'val_{steps:06}.json'), 'sequence', 'frame')
        if start.keys() != finish.keys() or (short_reference is not None and start.keys() != short_reference.keys()):
            raise ValueError(f'{arm}: validation windows changed')
        if short_reference is None:
            short_reference = start
        replay = [
            (abs(start[key][cond+'_psnr'] - short_reference[key][cond+'_psnr']), key, cond)
            for key in start for cond in ('matched', 'zero')
        ]
        peak, frame, condition = max(replay)
        if smoke and peak > INITIALIZATION_TOLERANCE:
            raise ValueError(f'{arm}: initialized head differs from control')
        initialization = dict(max_psnr_error=peak, passes=peak <= INITIALIZATION_TOLERANCE,
                              failures=sum(error > INITIALIZATION_TOLERANCE for error, _, _ in replay),
                              worst_case=dict(sequence=frame[0], frame=frame[1], condition=condition,
                                              arm_psnr=start[frame][condition+'_psnr'],
                                              control_psnr=short_reference[frame][condition+'_psnr']))
        for key, row in finish.items():
            if any(row[cond + '_gaussian_count'] != short_reference[key][cond + '_gaussian_count']
                   for cond in ('matched', 'zero')):
                raise ValueError(f'{arm}/{key}: Gaussian budget changed')
        if not smoke:
            camera_hashes = hashes(root / f'{arm}_train.cameras.sha256')
            for key, value in camera_hashes.items():
                if digest(results / 'source_view_supervision/camera_manifests' / key) != value:
                    raise ValueError(f'{arm}: camera manifest changed for {key}')
        arms[arm] = dict(short=finish, weights=weight_hashes, update_seconds=chain[-1].get('elapsed_seconds'),
                         initialization=initialization)
    return arms, config_reference


def means(rows, labels):
    return {label: {metric: fmean(score(row, label, metric) for row in rows) for metric in METRICS}
            for label in labels}


def milestone(root, results, step):
    expected = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                       'sequence', 'frame')
    arms, first = {}, None
    for arm in ('subpixel', 'multiscale'):
        folder = root / f'{arm}_train'
        checkpoint = folder / f'step_{step:06}.pt'
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if weights['step'] != step or weights['head'] != ARMS[arm][0]:
            raise ValueError(f'{arm}: checkpoint step or head changed')
        validation_step = {4000: 4034, 8000: 8068}[step]
        log = (folder / 'train.jsonl').read_text().splitlines()[:validation_step]
        batch = [json.loads(line) for line in log]
        order = [(row['step'], row['sequence'], row['frame']) for row in batch]
        if [row[0] for row in order] != list(range(1, validation_step + 1)) or (first is not None and first != order):
            raise ValueError(f'{arm}: partial schedules do not match')
        first = order
        file = folder / f'val_{validation_step:06}.json'
        rows = indexed(read_json(file), 'sequence', 'frame')
        if rows.keys() != expected.keys():
            raise ValueError(f'{arm}: milestone validation cohort changed')
        domains = {domain: [row for (name, _), row in rows.items()
                            if name.startswith('Town') == (domain == 'eventscape')]
                   for domain in ('dsec', 'eventscape')}
        arms[arm] = dict(weight_sha256=digest(checkpoint), val_sha256=digest(file),
                         training_seconds=batch[-1]['elapsed_seconds'],
                         metrics={domain: means(group, ('matched', 'zero')) for domain, group in domains.items()})
    return dict(snapshot_step=step, validation_step=validation_step, arms=arms)


def replay_milestone(root, results, step):
    reference = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                        'sequence', 'frame')
    progress = milestone(root, results, step)
    exact = {}
    for arm in ('subpixel', 'multiscale'):
        directory = root / f'{arm}_replay_{step}'
        config = read_json(directory / 'config.json')
        checkpoint_sha = progress['arms'][arm]['weight_sha256']
        if (config['steps'] or not config['validation_only'] or not config['known_source_intrinsics']
                or config['head'] != ARMS[arm][0] or digest(Path(config['init_head'])) != checkpoint_sha):
            raise ValueError(f'{arm}: snapshot replay did not use the locked weights and camera protocol')
        for field, dataset in (('dsec_temporal_cameras', 'dsec_temporal_cameras'),
                               ('eventscape_cameras', 'eventscape_rgbd_cameras')):
            installed = Path(config[field]) / 'val.json'
            archived = results / 'source_view_supervision/camera_manifests' / dataset / 'val.json'
            if digest(installed) != digest(archived):
                raise ValueError(f'{arm}/{dataset}: the fixed validation camera manifest changed')
        data = directory / 'val_000000.json'
        rows = indexed(read_json(data), 'sequence', 'frame')
        if rows.keys() != reference.keys():
            raise ValueError(f'{arm}: checkpoint replay does not use the same 144 validation windows')
        for key, row in rows.items():
            if row['sources'] != [key[1], key[1]+2]:
                raise ValueError(f'{arm}/{key}: original source cameras changed')
            if (row['target'] != key[1]+4
                    or any(row[f'{mode}_gaussian_count'] != reference[key][f'{mode}_gaussian_count']
                           for mode in ('matched', 'zero'))):
                raise ValueError(f'{arm}/{key}: target or Gaussian budget changed')
        domains = {domain: [row for (scene, _), row in rows.items()
                            if scene.startswith('Town') == (domain == 'eventscape')]
                   for domain in ('dsec', 'eventscape')}
        metrics = {domain: means(group, ('matched', 'zero')) for domain, group in domains.items()}
        later = progress['arms'][arm]['metrics']
        exact[arm] = dict(weight_sha256=checkpoint_sha, replay_sha256=digest(data), metrics=metrics,
                          psnr_delta_vs_later={domain: {mode: metrics[domain][mode]['psnr']
                                                       - later[domain][mode]['psnr']
                                                       for mode in ('matched', 'zero')} for domain in domains})
    baseline = {domain: means([row for (scene, _), row in reference.items()
                               if scene.startswith('Town') == (domain == 'eventscape')], ('matched', 'zero'))
                for domain in ('dsec', 'eventscape')}
    return dict(snapshot_step=step, replay=exact, baseline=baseline, subsequent_training_validation=progress)


def select(root, results):
    audited, config = audit_training(root, 'train', results)
    manifest = results / 'dsec_wide_nvs/cameras.json'
    cameras = read_json(manifest)
    camera_hash = digest(manifest)
    expected_short = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                             'sequence', 'frame')
    expected_wide = {
        (name, tuple(window['frames'][i] for i in cameras['source_offsets']), window['frames'][offset], offset)
        for name, sequence in cameras['sequences'].items() if sequence['used_as_validation']
        for window in sequence['windows'] for offset in cameras['target_offsets']
    }
    summaries = {}
    for arm, info in audited.items():
        if info['short'].keys() != expected_short.keys():
            raise ValueError(f'{arm}: short evaluation does not use the original fixed cohort')
        report = read_json(root / f'{arm}_train/wide_validation.json')
        if report['camera_manifest_sha256'] != camera_hash or report['weights_sha256'] != info['weights']['12000']:
            raise ValueError(f'{arm}: wide validation camera or scene checkpoint changed')
        wide = {(row['sequence'], tuple(row['sources']), row['target'], row['target_offset']): row['scores']
                for row in report['results']}
        if wide.keys() != expected_wide or len(wide) != len(report['results']) or len(wide) != 72:
            raise ValueError(f'{arm}: wide evaluation does not use the original fixed cohort')
        short_domains = {domain: [row for (seq, _), row in info['short'].items()
                                 if seq.startswith('Town') == (domain == 'eventscape')]
                         for domain in ('dsec', 'eventscape')}
        if [len(rows) for rows in short_domains.values()] != [27, 117]:
            raise ValueError('Short validation domain counts changed')
        summaries[arm] = dict(
            weights=info['weights'], update_seconds=info['update_seconds'],
            initialization=info['initialization'],
            short={domain: means(rows, ('matched', 'zero')) for domain, rows in short_domains.items()},
            wide={'all': means(list(wide.values()), ('epf_predicted', 'epf_zero')),
                  'extrapolation': means([row for key, row in wide.items() if key[-1] > 50],
                                         ('epf_predicted', 'epf_zero'))})
    control = summaries['control']
    gates = {}
    for arm, report in summaries.items():
        short_delta = {key: row['matched']['psnr'] - control['short'][key]['matched']['psnr']
                       for key, row in report['short'].items()}
        wide_delta = {key: row['epf_predicted']['psnr'] - control['wide'][key]['epf_predicted']['psnr']
                      for key, row in report['wide'].items()}
        rendering_passes = (all(value >= -SHORT_PSNR_TOLERANCE for value in short_delta.values())
                            and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
        initialization_passes = report['initialization']['passes']
        gates[arm] = dict(short_delta=short_delta, wide_delta=wide_delta, rendering_passes=rendering_passes,
                          initialization_passes=initialization_passes,
                          passes=rendering_passes and initialization_passes)
    passing = [key for key in ARMS if gates[key]['passes']]
    winner = max(passing, key=lambda key: gates[key]['wide_delta']['all'], default=None)
    return dict(summaries=summaries, camera_sha256=camera_hash, config=config, gates=gates, selected=winner)


def held_out(root, results):
    selection = read_json(root / 'selection.json')
    winner = selection['selected']
    if winner not in ARMS or winner == 'control':
        raise ValueError('No validation-selected adapter to evaluate')
    historical = results / 'visibility_fusion/test_visibility'
    wide_reference = read_json(results / 'warm_geometry_swap/dsec.json')

    def wide_key(row):
        return row['sequence'], tuple(row['sources']), row['target'], row['target_offset']

    expected_wide = {wide_key(row) for row in wide_reference['results'] if row['sequence'] == 'thun_00_a'}
    short, wide = {}, {}
    for arm in ('control', winner):
        folder = root / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        weights = selection['summaries'][arm]['weights']['12000']
        if (config['steps'] != 0 or config.get('validation_only') or not config['known_source_intrinsics']
                or config['head'] != ARMS[arm][0] or digest(Path(config['init_head'])) != weights):
            raise ValueError(f'{arm}: short holdout weights or protocol changed')
        domains = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            filename = f'val_test_{domain}.json'
            expected = indexed(read_json(historical / filename), 'sequence', 'frame')
            rows = indexed(read_json(folder / filename), 'sequence', 'frame')
            if rows.keys() != expected.keys() or len(rows) != count:
                raise ValueError(f'{arm}: short holdout cohort changed')
            domains[domain] = dict(queries=count, means=means(list(rows.values()), ('matched', 'zero')))
        short[arm] = domains
        report = read_json(root / f'{arm}_train/wide_holdout.json')
        rows = {wide_key(row): row['scores'] for row in report['results']}
        if (rows.keys() != expected_wide or len(report['results']) != 12 or len(rows) != 12
                or report['camera_manifest_sha256'] != selection['camera_sha256'] or report['weights_sha256'] != weights):
            raise ValueError(f'{arm}: wide holdout cohort, cameras or checkpoint changed')
        wide[arm] = dict(queries=len(rows), means=means(list(rows.values()), ('epf_predicted', 'epf_zero')))
    return dict(selected=winner, selection_sha256=digest(root / 'selection.json'), short=short, wide=wide)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('results', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--holdout', action='store_true')
    mode.add_argument('--milestone', type=int, choices=(4000, 8000))
    mode.add_argument('--replay-milestone', type=int, choices=(4000, 8000))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.smoke:
        results, _ = audit_training(args.work, 'smoke', args.results)
        print(json.dumps({arm: {key: value for key, value in info.items() if key != 'short'}
                          for arm, info in results.items()}, indent=2))
    else:
        if args.milestone:
            result = milestone(args.work, args.results, args.milestone)
        elif args.replay_milestone:
            result = replay_milestone(args.work, args.results, args.replay_milestone)
        else:
            result = (held_out if args.holdout else select)(args.work, args.results)
        with args.out.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
