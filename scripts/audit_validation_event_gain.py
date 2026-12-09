"""Measure how much a validation PSNR gain depends on real events."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean


ADAPTERS = 'gaussian_adapters/validation_1203'
ARMS = {
    'dvlt_swap': ('dvlt_feature_swap/validation', 'original'),
    'color': (f'{ADAPTERS}/control_train', 'original'),
    'otg': (f'{ADAPTERS}/subpixel_train', 'color'),
    'multiscale': (f'{ADAPTERS}/multiscale_train', 'color'),
    'feature_readout': ('feature_readout/validation_1203/train', 'original'),
    'shape': ('depth_gauge/validation_1203/shape_train', 'original'),
    'scale': ('depth_gauge/validation_1203/scale_train', 'original'),
}


def index(rows, wide, suffix=''):
    indexed = {}
    for row in rows:
        if wide:
            key = (row['sequence'], tuple(row['sources']), row['target'], row['target_offset'])
            scores = tuple(row['scores'][f'{name}{suffix}']['psnr']
                           for name in ('epf_predicted', 'epf_zero'))
        else:
            frame = row['frame']
            if row.get('sources', [frame, frame + 2]) != [frame, frame + 2] or row.get('target', frame + 4) != frame + 4:
                raise ValueError(f'Short-window sampling differs at {row["sequence"]}/{frame}')
            key = (row['sequence'], frame)
            scores = tuple(row[f'{name}{suffix}']['psnr'] if suffix else row[f'{name}_psnr']
                           for name in ('matched', 'zero'))
        if key in indexed or not all(isfinite(score) for score in scores):
            raise ValueError(f'Repeated query or nonfinite PSNR at {key}')
        indexed[key] = scores
    return indexed


def compare(candidate, reference, keys, include_input_intervals=False):
    by_sequence = defaultdict(list)
    for key in sorted(keys):
        real, zero = (value - base for value, base in zip(candidate[key], reference[key], strict=True))
        by_sequence[key[0]].append((real, zero, real - zero))
    rows = [row for group in by_sequence.values() for row in group]
    effects = {
        name: fmean(row[i] for row in rows)
        for i, name in enumerate(('real_delta_db', 'zero_delta_db', 'real_minus_zero_delta_db'))
    }
    # Resample whole sequences, retaining all correlated queries within each draw.
    rng = Random(1203)
    columns = (2, 0, 1) if include_input_intervals else (2,)
    blocks = [tuple(sum(row[i] for row in group) for i in columns) + (len(group),)
              for group in by_sequence.values()]
    draws = [[] for _ in columns]
    for _ in range(10000):
        *totals, counts = zip(*rng.choices(blocks, k=len(blocks)), strict=True)
        for samples, values in zip(draws, totals, strict=True):
            samples.append(sum(values) / sum(counts))
    intervals = []
    for samples in draws:
        samples.sort()
        intervals.append([samples[249], samples[9749]] if len(blocks) > 1 else None)
    result = dict(queries=len(rows), sequences=len(blocks), **effects,
                real_minus_zero_cluster_percentiles_db=intervals[0],
                increased_real_minus_zero_queries=sum(row[2] > 0 for row in rows),
                by_sequence={name: dict(queries=len(group), real_delta_db=fmean(row[0] for row in group),
                                        zero_delta_db=fmean(row[1] for row in group))
                             for name, group in by_sequence.items()})
    if include_input_intervals:
        result.update(real_cluster_percentiles_db=intervals[1], zero_cluster_percentiles_db=intervals[2])
    return result


def audit(root):
    hashes = {}

    def load(name):
        contents = (root / name).read_bytes()
        hashes[name] = sha256(contents).hexdigest()
        return json.loads(contents)

    camera_path = 'dsec_wide_nvs/cameras.json'
    manifest = load(camera_path)
    wide_keys = {
        (name, tuple(window['frames'][idx] for idx in manifest['source_offsets']), window['frames'][offset], offset)
        for name, sequence in manifest['sequences'].items() if sequence['used_as_validation']
        for window in sequence['windows'] for offset in manifest['target_offsets']
    }

    def load_wide(name, suffix='', archived_reference=False):
        data = load(name)
        if data['camera_manifest_sha256'] != hashes[camera_path]:
            raise ValueError(f'Camera manifest changed for {name}')
        rows = data['results']
        if archived_reference:
            rows = [row for row in rows if manifest['sequences'][row['sequence']]['used_as_validation']]
        scores = index(rows, wide=True, suffix=suffix)
        if scores.keys() != wide_keys:
            raise ValueError(f'Wide validation queries changed for {name}')
        return scores

    short = {'original': index(load('warm_geometry_interpolation/original/val_000000.json'), wide=False)}
    wide = {'original': load_wide('warm_geometry_swap/dsec.json', archived_reference=True)}
    for arm, (folder, _) in ARMS.items():
        if arm == 'dvlt_swap':
            short[arm] = index(load(f'{folder}/short/val_000000.json'), wide=False, suffix='_features')
            wide[arm] = load_wide(f'{folder}/wide.json', suffix='_features')
        else:
            short[arm] = index(load(f'{folder}/val_012000.json'), wide=False)
            wide[arm] = load_wide(f'{folder}/wide_validation.json')
        if short[arm].keys() != short['original'].keys():
            raise ValueError(f'Short validation queries changed for {arm}')

    domains = {name: {key for key in short['original'] if key[0].startswith('Town') == (name == 'eventscape')}
               for name in ('dsec', 'eventscape')}
    if [len(keys) for keys in domains.values()] != [27, 117] or len(wide_keys) != 72:
        raise ValueError('Unexpected validation split size')
    offsets = {str(offset): {key for key in wide_keys if key[-1] == offset}
               for offset in manifest['target_offsets']}
    groups = {'all': wide_keys, 'extrapolation': {key for key in wide_keys if key[-1] > 50}, **offsets}
    arms = {
        arm: dict(reference=reference,
                  short={group: compare(short[arm], short[reference], keys) for group, keys in domains.items()},
                  wide={group: compare(wide[arm], wide[reference], keys) for group, keys in groups.items()})
        for arm, (_, reference) in ARMS.items()
    }
    return dict(split='validation', bootstrap=dict(unit='sequence', draws=10000, seed=1203),
                arms=arms, input_sha256=hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = audit(args.results)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
