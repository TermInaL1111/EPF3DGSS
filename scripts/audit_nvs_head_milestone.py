"""Check paired training prefixes using only fixed validation windows."""

import argparse
from hashlib import sha256
from itertools import islice
import json
from statistics import fmean

import torch

from audit_nvs_504 import digest, index, read, scores
from audit_nvs_pixel_attributes import BASE, HEADS, NEW, WORK, compare_geometry, source_gray_scores


def audit(checkpoint_step, validation_step, candidate='pixel'):
    initial = torch.load(BASE, map_location='cpu', weights_only=True)['model']
    roster = index(read(BASE.with_name('val_012000.json')), 144)
    reports, windows, orders, configs, aligned_counts = {}, {}, {}, {}, {}
    reference = 'appearance_control' if candidate == 'appearance' else 'control'
    arms = (reference, candidate)
    for arm in arms:
        folder = WORK / f'{arm}_train'
        config = read(folder / 'config.json')
        assert config.pop('head') == HEADS[arm] and config.pop('out') == str(folder)
        assert config['steps'] == 12000 and config['validation_only'] and config['init_head'] == str(BASE)
        configs[arm] = config
        checkpoint = folder / f'step_{checkpoint_step:06d}.pt'
        snapshot = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = snapshot['model']
        assert snapshot['step'] == checkpoint_step and snapshot['head'] == HEADS[arm]
        assert snapshot['image_size'] == 504 and state.keys() == initial.keys() | NEW[arm]
        assert all(torch.equal(state[key], value) for key, value in initial.items()
                   if not key.startswith(('gs_head.', 'field_features.', 'geometry_features.')))
        with (folder / 'train.jsonl').open() as stream:
            steps = [json.loads(line) for line in islice(stream, validation_step)]
        assert [row['step'] for row in steps] == list(range(1, validation_step + 1))
        orders[arm] = [(row['sequence'], row['frame']) for row in steps]
        if candidate == 'appearance':
            assert config['source_raster_weight'] == .5
            assert all(row['source_raster_loss'] >= 0 for row in steps)
            aligned_counts[arm] = [row['aligned_source_pixels'] for row in steps]
        validation = folder / f'val_{validation_step:06d}.json'
        start = folder / 'val_000000.json'
        before = index(read(start), 144)
        after = index(read(validation), 144)
        assert before.keys() == after.keys() == roster.keys()
        compare_geometry(before, after)
        windows[arm] = after
        reports[arm] = dict(checkpoint_sha256=digest(checkpoint), initial_scores_sha256=digest(start),
                            validation_sha256=digest(validation), elapsed_seconds=steps[-1]['elapsed_seconds'])
    assert orders[reference] == orders[candidate] and configs[reference] == configs[candidate]
    if aligned_counts:
        assert aligned_counts[reference] == aligned_counts[candidate]
    compare_geometry(windows[reference], windows[candidate])
    validation = {}
    for domain in ('dsec', 'eventscape'):
        identities = [key for key in roster if key[0].startswith('Town') == (domain == 'eventscape')]
        base, updated = ({key: windows[arm][key] for key in identities} for arm in arms)
        validation[domain] = {
            'queries': len(identities), 'control': scores(base), candidate: scores(updated),
            'delta_psnr_db': {mode: fmean(updated[key][f'{mode}_psnr'] - base[key][f'{mode}_psnr']
                                         for key in identities) for mode in ('matched', 'zero')},
        }
        if candidate == 'appearance':
            validation[domain]['aligned_source_gray'] = {}
            for mode in ('matched', 'zero'):
                first, second = source_gray_scores(base, updated, identities, mode)
                validation[domain]['aligned_source_gray'][mode] = dict(control=first, appearance=second)
    return dict(checkpoint_step=checkpoint_step, validation_step=validation_step,
                base_sha256=digest(BASE), train_order_sha256=sha256(json.dumps(orders[reference]).encode()).hexdigest(),
                distinct_training_windows=len(set(orders[reference])), arms=reports, validation=validation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint_step', type=int)
    parser.add_argument('validation_step', type=int)
    parser.add_argument('--candidate', choices=('pixel', 'sparse', 'appearance'), default='pixel')
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoint_step, args.validation_step, args.candidate), indent=2, allow_nan=False))
