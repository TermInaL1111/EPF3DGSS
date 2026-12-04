"""Check frozen weights and select Replica adaptation checkpoints using room0 only."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch


BASE = Path('/data/userwj/epf-runs/weight_backups/2026-12-02_photometric_sweep/octree_visibility_12k.pt')
REFERENCE = Path('results/replica_epf')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify_views(report, reference):
    keys = ('target_frame', 'source_frames', 'target_seconds', 'source_seconds')
    if (len(report['rows']) != 49 or len(reference['rows']) != 49
            or any(report[key] != reference[key] for key in (
                'scene', 'events_sha256', 'config_sha256', 'timestamp_sha256', 'reference_pose_sha256', 'target_camera'))
            or any(any(x[field] != y[field] for field in keys)
                   for x, y in zip(report['rows'], reference['rows'], strict=True))):
        raise ValueError('The adapted checkpoint was evaluated with different Replica inputs or queries')
    if report.get('input_events') != 'zero' and abs(report['trajectory']['ate_m'] - reference['trajectory']['ate_m']) > 1e-6:
        raise ValueError('The frozen source geometry did not replay')


def summaries(work, split_file, smoke):
    split, config = read(split_file), read(work / 'run.json')
    base = torch.load(BASE, map_location='cpu', weights_only=True)['model']
    expected = 24 if smoke else split['training_steps_per_arm']
    prefix = 'gs_head.color_head.' if config['arm'] in ('color', 'contrast') else 'gs_head.'
    changed = {name for name in base if name.startswith(prefix)}
    if (config['steps'] != expected or config['split_sha256'] != digest(split_file)
            or digest(BASE) != split['source_checkpoint_sha256'] or config['base_sha256'] != split['source_checkpoint_sha256']
            or changed != set(config['trainable_parameters'])):
        raise ValueError('The locked training budget, model, or parameter selection changed')
    train = [json.loads(line) for line in (work / 'train.jsonl').read_text().splitlines()]
    if ([row['step'] for row in train] != list(range(1, expected + 1))
            or set(row['scene'] for row in train) != set(split['train'])
            or any(row['sources'] != [row['target'] - 1, row['target'] + 1] for row in train)):
        raise ValueError('The adaptation used a different training cohort')
    validation = split['validation'][0]
    original = read(REFERENCE / validation / 'results.json')
    checkpoints = {}
    for step in ((24,) if smoke else (4000, 8000, 12000)):
        name = f'step_{step:06d}'
        path = work / f'{name}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        expected_adaptation = {field: config[field] for field in ('arm', 'split_sha256', 'base_sha256')}
        if (state['step'] != step or state['model'].keys() != base.keys()
                or any(not torch.equal(base[key], state['model'][key]) for key in base.keys() - changed)
                or not any(not torch.equal(base[key], state['model'][key]) for key in changed)
                or state['replica_adaptation'] != expected_adaptation):
            raise ValueError(f'{name}: changed frozen tensors or missing learned tensors')
        record = read(work / 'validation' / name / 'results.json')
        verify_views(record, original)
        weights_hash = digest(path)
        if record['weights_sha256'] != weights_hash:
            raise ValueError('The rendered validation checkpoint differs')
        checkpoints[name] = dict(weights_sha256=weights_hash, scores=record['scores'])

    if config['arm'] == 'contrast':
        for name, item in checkpoints.items():
            zero = read(work / 'zero' / name / 'results.json')
            verify_views(zero, original)
            if zero.get('input_events') != 'zero' or zero['weights_sha256'] != item['weights_sha256']:
                raise ValueError('Expected all-zero events with the same snapshot')
            item['zero'] = zero['scores']
            item['real_minus_zero_db'] = {
                key: item['scores'][key]['psnr'] - item['zero'][key]['psnr']
                for key in ('direct_grayscale', 'log_affine_grayscale')}
    def psnr(record):
        return record['scores']['log_affine_grayscale']['psnr']

    top = max(checkpoints, key=lambda key: psnr(checkpoints[key]))
    accepted = not smoke and psnr(checkpoints[top]) > psnr(original)
    if config['arm'] == 'contrast':
        accepted = accepted and min(checkpoints[top]['real_minus_zero_db'].values()) > 0
    return dict(arm=config['arm'], steps=expected, split_sha256=digest(split_file), validation_scene=validation,
                order_sha256=sha256(json.dumps([(r['scene'], r['target']) for r in train]).encode()).hexdigest(),
                train_seconds=train[-1]['elapsed_seconds'], validation=checkpoints,
                original_scores=original['scores'], best_candidate=top,
                selected=(top if accepted else None))


def test_report(work, split_file):
    split, selection = read(split_file), read(work / 'selection.json')
    if not selection['selected'] or selection['split_sha256'] != digest(split_file):
        raise ValueError('The test was not opened by the room0 validation selection')
    selected = selection['validation'][selection['selected']]['weights_sha256']
    scene = split['test'][0]
    reference = read(REFERENCE / scene / 'results.json')
    metrics = {}
    for arm, weights in (('original', split['source_checkpoint_sha256']), ('selected', selected)):
        results = {}
        for mode in ('real', 'zero'):
            record = read(work / 'test' / arm / mode / 'results.json')
            verify_views(record, reference)
            if record['weights_sha256'] != weights or (mode == 'zero') != (record.get('input_events') == 'zero'):
                raise ValueError('The test source checkpoint or event mode changed')
            results[mode] = record['scores']
        metrics[arm] = results
    return dict(scene=scene, selection_sha256=digest(work / 'selection.json'), scores=metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'select', 'test'))
    for name in ('work', 'split', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = (test_report(args.work, args.split) if args.phase == 'test'
              else summaries(args.work, args.split, args.phase == 'smoke'))
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError('An earlier adaptation audit differs')
    if not args.output.exists():
        args.output.write_text(payload)
