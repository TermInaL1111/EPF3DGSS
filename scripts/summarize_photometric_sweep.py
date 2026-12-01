"""Verify equal-budget NVS experiments and select a variant on validation."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

from summarize_attribute_supervision import manifest_windows, read_json
from summarize_visibility_fusion import DATASETS, TEST_COUNTS, compare, indexed

LOSSES = {'control': (0, 0), 'mse': (1, 0), 'mse_gradient': (1, 0.2)}
STEPS = 2000


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def with_cameras(config, cameras):
    if cameras is None:
        return config
    keys = ('dsec_temporal_cameras', 'eventscape_cameras')
    return config | {key: str(cameras / Path(config[key]).name) for key in keys}


def select(root, cameras=None, hashes=None):
    configs = {arm: read_json(root / arm / 'config.json') for arm in LOSSES}
    config = configs['control']
    shared = {k: v for k, v in config.items() if k != 'out'}
    if (config['steps'] != STEPS or config['val_limit'] != 144
            or not config['validation_only'] or not config['known_source_intrinsics']
            or config['geometry'] != 'predicted' or config['head'] != 'octree_pixel_visibility_only'):
        raise ValueError('Unexpected photometric sweep protocol')
    schedule = None
    rows = {}
    weights = {}
    config = with_cameras(config, cameras)
    train_windows = set.union(*(manifest_windows(config, dataset, 'train') for dataset in DATASETS))
    for arm, (mse, gradient) in LOSSES.items():
        current = configs[arm].copy()
        current.pop('out')
        if (current.pop('mse_weight', 0), current.pop('gradient_weight', 0)) != (mse, gradient) or current != shared:
            raise ValueError(f'Mismatched configuration for {arm}')
        with (root / arm / 'train.jsonl').open() as stream:
            steps = [(r['step'], r['sequence'], r['frame']) for r in map(json.loads, stream)]
        if ([s[0] for s in steps] != list(range(1, STEPS + 1))
                or (schedule is not None and steps != schedule)
                or any(s[1:] not in train_windows for s in steps)):
            raise ValueError(f'Mismatched training schedule for {arm}')
        schedule = steps
        rows['average' if arm == 'control' else arm] = indexed(
            read_json(root / arm / f'val_{STEPS:06}.json'), 'sequence', 'frame')
        checkpoint = f'{arm}/step_{STEPS:06}.pt'
        weights[arm] = hashes[checkpoint] if hashes is not None else digest(root / checkpoint)

    validation = {}
    for dataset in DATASETS:
        keys = manifest_windows(config, dataset, 'val')
        validation[dataset] = compare({arm: {k: row for k, row in table.items() if k in keys}
                                       for arm, table in rows.items()}, ('matched', 'zero'))
    if any(len(table) != 144 for table in rows.values()) or sum(v['windows'] for v in validation.values()) != 144:
        raise ValueError('Unexpected validation cohort')
    deltas = {arm: [v['vs_average'][arm] for v in validation.values()] for arm in LOSSES if arm != 'control'}
    ranking = {arm: fmean(d['psnr']['delta'] for d in values) for arm, values in deltas.items()}
    eligible = [arm for arm, values in deltas.items()
                if all(d['psnr']['delta'] >= 0 and d['lpips_vgg']['delta'] <= 0.005 for d in values)]
    winner = max(eligible, key=ranking.__getitem__) if eligible else 'control'
    inputs = hashes if hashes is not None else {
        key: digest(Path(config[key])) for key in ('geometry_checkpoint', 'init_head')}
    return dict(selected=winner, ranking=ranking, validation=validation, checkpoint_sha256=weights,
                frozen_geometry_sha256=inputs['geometry_checkpoint'], initialization_sha256=inputs['init_head'])


def test(root, selection, cameras=None):
    winner = selection['selected']
    config = with_cameras(read_json(root / 'control' / 'config.json'), cameras)
    candidates = {'average': 'control'}
    if winner != 'control':
        candidates[winner] = winner
    outcomes = {}
    for dataset, count in TEST_COUNTS.items():
        mvsec = dataset == 'mvsec'
        filename = 'mvsec.json' if mvsec else f'val_test_{dataset}.json'
        ids = ('flight', 'start') if mvsec else ('sequence', 'frame')
        arms = {name: indexed(read_json(root / f'test_{arm}' / filename), *ids)
                for name, arm in candidates.items()}
        keys = arms['average'].keys()
        if len(keys) != count or (not mvsec and keys != manifest_windows(config, dataset, 'test')):
            raise ValueError(f'Unexpected held-out cohort for {dataset}')
        if mvsec:
            for rows in arms.values():
                if rows.keys() != keys or any(rows[key][field] != arms['average'][key][field]
                                              for key in keys for field in ('sources', 'target', 'query_raster_intrinsics')):
                    raise ValueError('Mismatched MVSEC frames or intrinsics')
        outcomes[dataset] = compare(arms, ('matched', 'zero', 'zero_appearance'))
    return dict(selection=selection, test=outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--archived-cameras', type=Path)
    args = parser.parse_args()
    if args.selection:
        report = test(args.root, read_json(args.selection), args.archived_cameras)
    else:
        hashes = read_json(args.root / 'checkpoint_hashes.json') if args.archived_cameras else None
        report = select(args.root, args.archived_cameras, hashes)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
