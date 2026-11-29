"""Audit archived NVS splits, camera-window selection, and sampling units."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from summarize_attribute_supervision import manifest_windows, read_json
from summarize_source_view_supervision import index


def reused_frame_count(keys, first, last):
    """Count windows intersecting another window in the same sequence."""
    by_sequence = defaultdict(list)
    for sequence, start in keys:
        by_sequence[sequence].append(start)
    reused = 0
    for starts in by_sequence.values():
        starts.sort()
        for i, start in enumerate(starts):
            previous = i > 0 and start + first <= starts[i - 1] + last
            following = i + 1 < len(starts) and starts[i + 1] + first <= start + last
            reused += previous or following
    return reused


def camera_splits(archive, configs):
    dirs = {
        'dsec_temporal_cameras': archive / 'camera_manifests' / 'dsec_temporal_cameras',
        'eventscape_cameras': archive / 'camera_manifests' / 'eventscape_rgbd_cameras',
    }
    data = {}
    for dataset, key in (('dsec', 'dsec_temporal_cameras'), ('eventscape', 'eventscape_cameras')):
        path = dirs[key]
        results = {}
        seen = set()
        for split in ('train', 'val', 'test'):
            file = path / f'{split}.json'
            record = read_json(file)
            keys = manifest_windows(dirs, dataset, split)
            sequences = {seq for seq, _ in keys}
            if seen & sequences:
                raise ValueError(f'{dataset} sequence leakage across splits')
            seen.update(sequences)
            if dataset == 'dsec':
                attempted = sum(row['attempted'] for row in record['sequences'].values())
                accepted = sum(row['accepted'] for row in record['sequences'].values())
            else:
                attempted, accepted = record['attempted'], record['windows']
                if record['split'] != split:
                    raise ValueError(f'Mislabeled EventScape {split} manifest')
            if accepted != len(keys) or not 0 < accepted <= attempted:
                raise ValueError(f'Inconsistent counts for {dataset}/{split}')
            if split != 'test':
                for arm, config in configs.items():
                    named = {name for name in config[split] if ('/' in name) == (dataset == 'eventscape')}
                    if sequences != named:
                        raise ValueError(f'{arm} config differs from {dataset}/{split} manifest')
            results[split] = dict(
                sequences=len(sequences), candidates=attempted, accepted=accepted,
                rejected=attempted-accepted, camera_manifest_sha256=sha256(file.read_bytes()).hexdigest(),
                windows_with_intersecting_frame_ranges=reused_frame_count(keys, 0, 4))
            if split == 'test':
                for arm in configs:
                    rows = read_json(archive / f'{arm}_12000' / f'val_test_{dataset}.json')
                    if index(rows, 'sequence', 'frame') != keys:
                        raise ValueError(f'{arm} scored different {dataset} test windows')
        data[dataset] = results
    return data


def audit(results):
    archive = results / 'source_view_supervision'
    configs = {arm: read_json(archive / f'{arm}_12000' / 'config.json')
               for arm in ('target', 'source', 'rgb_teacher')}
    seeds = sorted({config['seed'] for config in configs.values()})
    if any(c['target_offset'] != 4 for c in configs.values()):
        raise ValueError('Expected the three target-offset 4 runs')

    split_counts = camera_splits(archive, configs)
    reference = read_json(archive / 'evggs_mvsec_aligned.json')['results']
    expected = {(r['flight'], r['start']): (r['sources'], r['target']) for r in reference}
    for arm in configs:
        rows = read_json(archive / f'{arm}_12000' / 'mvsec.json')
        if index(rows, 'flight', 'start') != expected.keys():
            raise ValueError(f'{arm} scored different MVSEC windows')
        if any(expected[r['flight'], r['start']] != (r['sources'], r['target']) for r in rows):
            raise ValueError(f'{arm} has a different MVSEC source or target frame')

    wide = read_json(results / 'dsec_wide_nvs' / 'cameras.json')
    wide_sequences = wide['sequences']
    if set(wide_sequences) & set(configs['target']['train']):
        raise ValueError('DSEC wide-view sequence used for Gaussian-head training')
    validation = {seq for seq, row in wide_sequences.items() if row['used_as_validation']}
    if validation != set(wide_sequences) & set(configs['target']['val']):
        raise ValueError('DSEC wide-view validation membership differs from the training config')
    spans = {(seq, span['frames'][0]) for seq, row in wide_sequences.items() for span in row['windows']}
    if reused_frame_count(spans, 0, max(wide['target_offsets'])):
        raise ValueError('DSEC wide-view spans intersect within a sequence')

    return dict(
        paired_training_seeds=seeds, rendering_camera_splits=split_counts,
        mvsec=dict(flights=len({flight for flight, _ in expected}), windows=len(expected),
                   windows_with_intersecting_frame_ranges=reused_frame_count(expected, 0, 4)),
        dsec_wide=dict(sequences=len(wide_sequences), drives=len({name.rsplit('_', 1)[0] for name in wide_sequences}),
                       prior_validation_sequences=sorted(validation), spans=len(spans),
                       target_views=len(spans)*len(wide['target_offsets'])),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.results), indent=2, allow_nan=False) + '\n')
