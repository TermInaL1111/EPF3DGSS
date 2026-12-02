"""Verify and summarize the matched 50-frame DSEC rendering evaluation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean


ARMS = ('depth', 'depth_pose')
METRICS = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')
CONDITIONS = ('epf_predicted', 'epf_zero')


def read(path):
    return json.loads(path.read_bytes())


def summarize(work, reference, cameras):
    manifest = read(cameras)
    camera_hash = sha256(cameras.read_bytes()).hexdigest()
    arms = {'original': read(reference), **{arm: read(work / arm / 'dsec_wide.json') for arm in ARMS}}
    weights = read(work / 'evaluation_weights.json')
    for arm in ARMS:
        if arms[arm]['weights_sha256'] != weights[arm]['scene_sha256']:
            raise ValueError(f'{arm}: substituted Gaussian checkpoint differs from the audited scene')
    expected = {
        (name, tuple(window['frames'][i] for i in manifest['source_offsets']),
         window['frames'][offset], offset)
        for name, sequence in manifest['sequences'].items() for window in sequence['windows']
        for offset in manifest['target_offsets']
    }
    records = {}
    for arm, result in arms.items():
        if result['camera_manifest_sha256'] != camera_hash:
            raise ValueError(f'{arm}: camera manifest changed')
        records[arm] = {(row['sequence'], tuple(row['sources']), row['target'], row['target_offset']): row['scores']
                        for row in result['results']}
        if len(result['results']) != 84 or records[arm].keys() != expected:
            raise ValueError(f'{arm}: expected the original 84 unique queries')

    queries = sorted(expected)
    groups = {
        'all': queries,
        'interpolation': [key for key in queries if key[-1] < 50],
        'extrapolation': [key for key in queries if key[-1] > 50],
        'strict_holdout': [key for key in queries
                           if not manifest['sequences'][key[0]]['used_as_validation']],
    }
    if [len(keys) for keys in groups.values()] != [84, 63, 21, 12]:
        raise ValueError('Unexpected DSEC interpolation, extrapolation or strict holdout counts')
    report = {}
    for group, keys in groups.items():
        means, deltas = {}, {}
        for arm, rows in records.items():
            means[arm] = {condition: {metric: fmean(rows[key][condition][metric] for key in keys)
                                     for metric in METRICS} for condition in CONDITIONS}
            deltas[arm] = {condition: {metric: fmean(rows[key][condition][metric]
                                                    - records['original'][key][condition][metric] for key in keys)
                                      for metric in METRICS} for condition in CONDITIONS}
        report[group] = dict(windows=len(keys), means=means, delta_from_original=deltas)
    return dict(camera_manifest_sha256=camera_hash, results=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'reference', 'cameras', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = summarize(args.work, args.reference, args.cameras)
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
