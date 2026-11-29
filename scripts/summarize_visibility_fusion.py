"""Lock a Gaussian appearance variant on validation before scoring held-out data."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

from summarize_attribute_supervision import manifest_windows, metric_change, read_json
from summarize_multiscene_gaussians import METRICS
from summarize_source_view_supervision import scene_comparison


HEADS = {
    'average': 'octree_pixel',
    'visibility': 'octree_pixel_visibility_only',
    'event_support': 'octree_pixel_visibility',
}
DATASETS = ('dsec', 'eventscape')
TEST_COUNTS = dict(dsec=21, eventscape=463, mvsec=72)


def indexed(rows, scene, frame):
    lookup = {(row[scene], row[frame]): row for row in rows}
    if not lookup or len(lookup) != len(rows):
        raise ValueError('Expected nonempty unique evaluation windows')
    return lookup


def score(row, condition, metric):
    values = row.get(condition)
    value = values[metric] if values is not None else row[f'{condition}_{metric}']
    if not isfinite(value):
        raise ValueError(f'Nonfinite {condition} {metric}')
    return value


def compare(arms, conditions):
    reference = arms['average']
    if any(rows.keys() != reference.keys() for rows in arms.values()):
        raise ValueError('The arms have different evaluation windows')
    means = {
        arm: {condition: {metric: fmean(score(row, condition, metric) for row in rows.values())
                           for metric in METRICS} for condition in conditions}
        for arm, rows in arms.items()
    }
    improvements = {
        arm: {metric: metric_change(means['average']['matched'][metric], values['matched'][metric], direction)
              for metric, direction in METRICS.items()}
        for arm, values in means.items() if arm != 'average'
    }
    input_effect = {
        arm: {condition: {metric: metric_change(values[condition][metric],
                                               values['matched_calibrated' if condition.endswith('_calibrated')
                                                      else 'matched'][metric], direction)
                          for metric, direction in METRICS.items()}
              for condition in conditions if condition.startswith('zero')}
        for arm, values in means.items()
    }
    return dict(windows=len(reference), means=means, vs_average=improvements, input_effect=input_effect)


def camera_config(config, archived_cameras):
    if archived_cameras is None:
        return config
    return config | {key: str(archived_cameras / Path(config[key]).name)
                     for key in ('dsec_temporal_cameras', 'eventscape_cameras')}


def select(root, archived_cameras=None):
    configs = {arm: read_json(root / arm / 'config.json') for arm in HEADS}
    shared = [{k: v for k, v in config.items() if k not in ('head', 'out')} for config in configs.values()]
    if any(config != shared[0] for config in shared[1:]):
        raise ValueError('The arms differ beyond the appearance fusion choice')
    config = camera_config(shared[0], archived_cameras)
    if not config.get('validation_only') or not config.get('known_source_intrinsics'):
        raise ValueError('Selection requires validation-only predicted-pose runs with known intrinsics')
    steps = config['steps']
    hashes = read_json(root / 'checkpoint_hashes.json') if archived_cameras is not None else None
    train_windows = set.union(*(manifest_windows(config, dataset, 'train') for dataset in DATASETS))
    schedules, arms = {}, {}
    for arm, head in HEADS.items():
        folder = root / arm
        checkpoint = f'{arm}/step_{steps:06}.pt'
        present = checkpoint in hashes if hashes is not None else (root / checkpoint).is_file()
        if configs[arm]['head'] != head or not present:
            raise ValueError(f'Wrong head or missing final checkpoint for {arm}')
        with (folder / 'train.jsonl').open() as stream:
            schedules[arm] = [(row['step'], row['sequence'], row['frame']) for row in map(json.loads, stream)]
        arms[arm] = indexed(read_json(folder / f'val_{steps:06}.json'), 'sequence', 'frame')
    schedule = schedules['average']
    if len(schedule) != steps or any(other != schedule for other in schedules.values()):
        raise ValueError('Incomplete or mismatched training schedules')
    if any(row[0] != step for step, row in enumerate(schedule, 1)):
        raise ValueError('Training steps must be consecutive')
    width = len(train_windows)
    for start in range(0, steps, width):
        samples = [row[1:] for row in schedule[start:start + width]]
        if len(set(samples)) != len(samples) or set(samples) - train_windows:
            raise ValueError('Training windows differ from the manifests or repeat within a pass')

    validation = {}
    for dataset in DATASETS:
        valid = manifest_windows(config, dataset, 'val')
        validation[dataset] = compare({arm: {key: row for key, row in rows.items() if key in valid}
                                       for arm, rows in arms.items()}, ('matched', 'zero'))
    if sum(report['windows'] for report in validation.values()) != config['val_limit']:
        raise ValueError('Validation rows are missing or outside the domain manifests')
    # Take the strongest non-baseline arm to test even if neither improves both
    # validation domains. The test decision can still retain the baseline.
    candidates = tuple(arm for arm in HEADS if arm != 'average')
    ranking = {arm: fmean(report['vs_average'][arm]['psnr']['delta'] for report in validation.values())
               for arm in candidates}
    winner = max(candidates, key=ranking.__getitem__)
    return dict(steps=steps, training_windows=width, selected=winner, mean_validation_psnr_delta=ranking,
                validation=validation)


def held_out(root, selection, archived_cameras=None):
    selected = selection['selected']
    test = {}
    for dataset in (*DATASETS, 'mvsec'):
        mvsec = dataset == 'mvsec'
        filename = 'mvsec.json' if mvsec else f'val_test_{dataset}.json'
        keys = ('flight', 'start') if mvsec else ('sequence', 'frame')
        arms = {arm: indexed(read_json(root / f'test_{arm}' / filename), *keys) for arm in ('average', selected)}
        if len(arms['average']) != TEST_COUNTS[dataset]:
            raise ValueError(f'Unexpected number of held-out windows for {dataset}')
        conditions = ('matched', 'zero', 'zero_appearance')
        if mvsec:
            conditions += ('matched_calibrated', 'zero_appearance_calibrated')
            for key, row in arms['average'].items():
                if any(row[field] != arms[selected][key][field]
                       for field in ('sources', 'target', 'query_raster_intrinsics')):
                    raise ValueError(f'MVSEC source, target or intrinsics differ for {key}')
        else:
            config = camera_config(read_json(root / 'average' / 'config.json'), archived_cameras)
            declared = manifest_windows(config, dataset, 'test')
            if arms['average'].keys() - declared:
                raise ValueError(f'{dataset} contains windows outside the held-out manifest')
        test[dataset] = compare(arms, conditions)
        test[dataset]['paired_scene_comparison'] = scene_comparison(arms, lambda row, metric: score(row, 'matched', metric))
    adoption = all(test[dataset]['vs_average'][selected]['psnr']['delta'] > 0
                   and test[dataset]['vs_average'][selected]['lpips_vgg']['delta'] <= 0 for dataset in DATASETS)
    return dict(selection=selection, test=test, recommendation=selected if adoption else 'average')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--selection', type=Path, help='A previously locked validation report for held-out scoring')
    parser.add_argument('--archived-cameras', type=Path, help='Replay archived scores with checked-in camera manifests')
    args = parser.parse_args()
    selection = read_json(args.selection) if args.selection else select(args.root, args.archived_cameras)
    report = held_out(args.root, selection, args.archived_cameras) if args.selection else selection
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
