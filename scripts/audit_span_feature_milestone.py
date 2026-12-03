"""Validate one exact span-study checkpoint and report its fixed cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from select_geometry_interpolation import digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_feature_readout import PREFIX
from summarize_visibility_fusion import indexed, read_json


def audit(work, results, arm, step):
    run = work / f'{arm}_train'
    snapshot = run / f'step_{step:06d}.pt'
    config = read_json(run / 'config.json')
    original = torch.load(Path(config['init_head']), weights_only=True, map_location='cpu')['model']
    saved = torch.load(snapshot, weights_only=True, map_location='cpu')
    state = saved['model']
    extra = {name for name in state if name.startswith(PREFIX)}
    if (saved['step'] != step or state.keys() - extra != original.keys()
            or {name.split('.')[2] for name in extra} != {'0', '1', '2', '3'}
            or any(not torch.equal(state[name], value) for name, value in original.items())):
        raise ValueError('Wrong step or frozen Gaussian state changed')
    exposure = Counter()
    with (run / 'train.jsonl').open() as stream:
        for i in range(1, step + 1):
            row = json.loads(next(stream))
            if row['step'] != i:
                raise ValueError('Training prefix has missing or reordered steps')
            if row['sequence'].startswith('DSEC-span/'):
                exposure[(row['sources'][1] - row['frame'], row['target'] - row['frame'])] += 1
    elapsed_seconds = row['elapsed_seconds']
    out = work / f'{arm}_milestone_{step}'
    short = indexed(read_json(out / 'short/val_000000.json'), 'sequence', 'frame')
    base = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'), 'sequence', 'frame')
    wide = read_json(out / 'wide.json')
    old_wide = read_json(results / 'warm_geometry_swap/dsec.json')
    cameras = results / 'dsec_wide_nvs/cameras.json'
    val = {name for name, item in read_json(cameras)['sequences'].items() if item['used_as_validation']}
    wide_rows = {frames(row): row for row in wide['results']}
    reference = {frames(row): row for row in old_wide['results'] if row['sequence'] in val}
    if (short.keys() != base.keys() or len(short) != 144 or len(wide['results']) != 72
            or wide_rows.keys() != reference.keys() or wide['weights_sha256'] != digest(snapshot)
            or wide['camera_manifest_sha256'] != digest(cameras)):
        raise ValueError('Milestone checkpoint, camera manifest or cohort differs')
    for key, score in short.items():
        if (score['sources'] != [key[1], key[1]+2] or score['target'] != key[1]+4
                or any(abs(score[f'matched_source_depth_{metric}'] -
                           base[key][f'matched_source_depth_{metric}']) > 1e-5
                       for metric in ('pixels', 'absrel', 'metric_absrel', 'delta1'))):
            raise ValueError(f'{key}: short-window identity or frozen depth changed')
    for key, score in wide_rows.items():
        expected = reference[key]
        if (score['depth_scored_pixels'] != expected['depth_scored_pixels']
                or any(abs(score['metric_geometry']['epf_predicted'][metric] - value) > 2e-4
                       for metric, value in expected['metric_geometry']['epf_predicted'].items())):
            raise ValueError(f'{key}: long depth support or geometry changed')
    return dict(arm=arm, step=step, checkpoint_sha256=digest(snapshot),
                original_sha256=digest(Path(config['init_head'])), elapsed_seconds=elapsed_seconds,
                training_draws={f'{a}/{b}': count for (a, b), count in sorted(exposure.items())},
                short={domain: short_metrics([row for (seq, _), row in short.items()
                                              if seq.startswith('Town') == (domain == 'eventscape')])
                       for domain in DOMAINS},
                wide={group: wide_metrics([row for key, row in wide_rows.items() if group == 'all' or key[-1] > 50])
                      for group in ('all', 'extrapolation')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('varying', 'short'))
    parser.add_argument('step', type=int, choices=(4000, 8000))
    for name in ('work', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = audit(args.work, args.results, args.arm, args.step)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
