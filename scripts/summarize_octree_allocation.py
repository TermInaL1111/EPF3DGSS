"""Replay the completed equal-budget octree and local-splitting comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from summarize_visibility_fusion import DATASETS, TEST_COUNTS, compare, indexed, read_json


def summarize(archive):
    names = {'octree': 'octree', 'split': 'vg2gt_octree'}
    configs = {arm: read_json(archive / arm / 'config.json') for arm in names}
    settings = [{k: v for k, v in config.items() if k not in ('head', 'out')}
                for config in configs.values()]
    if (settings[0] != settings[1] or settings[0]['steps'] != 12000
            or any(configs[arm]['head'] != head for arm, head in names.items())):
        raise ValueError('Head settings beyond the allocation differ')

    def schedule(arm):
        with (archive / arm / 'train.jsonl').open() as source:
            return [(row['step'], row['sequence'], row['frame']) for row in map(json.loads, source)]

    train = schedule('octree')
    if [row[0] for row in train] != list(range(1, 12001)) or train != schedule('split'):
        raise ValueError('Expected 12,000 matching optimizer windows')
    results = {}
    for dataset in DATASETS:
        name = f'val_test_{dataset}.json'
        indexed_rows = {
            arm: indexed(read_json(archive / path / name), 'sequence', 'frame')
            for arm, path in (('average', 'split'), ('octree', 'octree'))
        }
        if len(indexed_rows['average']) != TEST_COUNTS[dataset]:
            raise ValueError(f'Unexpected {dataset} evaluation size')
        outcome = compare(indexed_rows, ('matched', 'zero'))
        for field in ('means', 'input_effect'):
            outcome[field]['split'] = outcome[field].pop('average')
        outcome['octree_vs_split'] = outcome.pop('vs_average')['octree']
        reference, octree = indexed_rows['average'], indexed_rows['octree']
        counts = [(row['matched_gaussian_count'], octree[key]['matched_gaussian_count'])
                  for key, row in reference.items()]
        outcome['views_with_half_gaussians'] = sum(before == 2*after for before, after in counts)
        outcome['gaussian_count_mean'] = {
            name: fmean(values) for name, values in zip(('split', 'octree'), zip(*counts), strict=True)
        }
        results[dataset] = outcome
    schedule_digest = sha256(json.dumps(train, separators=(',', ':')).encode()).hexdigest()
    return dict(arms=names, reference='split', training_steps=len(train),
                unique_training_windows=len({item[1:] for item in train}),
                ordered_training_windows_sha256=schedule_digest, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        json.dump(summarize(args.archive), stream, indent=2, allow_nan=False)
        stream.write('\n')
