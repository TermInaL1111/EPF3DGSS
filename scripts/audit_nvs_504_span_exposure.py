"""Verify the matched 504 exposure-only training arms."""
import argparse
import json
from statistics import fmean
from pathlib import Path

import torch

from audit_nvs_504 import METRICS, ROOT, digest, index, read, scores
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames, wide_metrics
from summarize_event_exposure import wide_report


def audit(phase):
    root = ROOT / 'span_exposure'
    initial_path = ROOT / 'visibility_train/step_012000.pt'
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    steps = 24 if phase == 'smoke' else 12000
    count = 4 if phase == 'smoke' else 144
    sequence_order, source_frames, checkpoints, validation = [], [], {}, []
    for arm in ('short', 'varying'):
        folder = root / f'{arm}_{phase}'
        saved = folder / f'step_{steps:06}.pt'
        state = torch.load(saved, map_location='cpu', weights_only=True)
        assert state['image_size'] == 504 and state['step'] == steps
        assert initial['model'].keys() == state['model'].keys()
        assert all(torch.equal(t, state['model'][k]) for k,t in initial['model'].items())
        assert state['gaussian_exposure']['readout.2.weight'].abs().max().item() > 0
        checkpoints[arm] = digest(saved)
        rows = [json.loads(line) for line in (folder / 'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1,steps+1))
        sequence_order.append([(r['sequence'],r['frame'],r.get('target')) for r in rows])
        source_frames.append([(r['sources'][0],r['sources'][1],r['target']) for r in rows if 'sources' in r])
        validation.append(index(read(folder / f'val_{steps:06}.json'),count))
    assert sequence_order[0] == sequence_order[1]
    short, varying = source_frames
    assert short and all(a+2==b for a,b,_ in short) and all(a+2<b for a,b,_ in varying)
    assert validation[0].keys() == validation[1].keys()
    baseline, candidate = validation
    summary = dict(short=scores(baseline), varying=scores(candidate),
                   delta={kind: {metric: fmean(candidate[key][f'{kind}_{metric}'] - baseline[key][f'{kind}_{metric}']
                                                for key in baseline) for metric in METRICS}
                          for kind in ('matched','zero')})
    report = dict(steps=steps, window_count=count, weights_sha256=checkpoints, initial_sha256=digest(initial_path),
                  span_training_steps=len(short), validation=summary)
    if phase == 'train':
        report.update(select(root, report, validation))
    return report


def select(root, report, validation):
    baseline = index(read(ROOT / 'visibility_train/val_012000.json'), 144)
    base_wide = read(ROOT / 'wide_controls/504_validation.json')
    assert base_wide['weights_sha256'] == report['initial_sha256']
    wide = {frames(row): row for row in base_wide['results']}
    assert len(wide) == len(base_wide['results']) == 72
    original_long = long_groups(wide)
    original_short = short_groups(baseline)
    arms = {}
    for arm, rows in zip(('short','varying'), validation, strict=True):
        assert rows.keys() == baseline.keys()
        for key,row in rows.items():
            for kind in ('matched', 'zero'):
                field = kind + '_gaussian_count'
                assert row[field] == baseline[key][field], (arm,key,field)
        arm_wide = wide_report(root / f'{arm}_train/wide.json', wide, base_wide['camera_manifest_sha256'],
                               report['weights_sha256'][arm])
        short = short_groups(rows)
        long = long_groups(arm_wide)
        delta_short = {d: short[d]['matched']['psnr']-original_short[d]['matched']['psnr'] for d in short}
        delta_long = {d: long[d]['nvs']['epf_predicted']['psnr']-original_long[d]['nvs']['epf_predicted']['psnr']
                      for d in long}
        passes = (all(value >= -SHORT_PSNR_TOLERANCE for value in delta_short.values())
                  and delta_long['all'] >= WIDE_PSNR_MIN_GAIN and delta_long['extrapolation'] >= 0)
        arms[arm] = dict(short=short, wide=long, delta_short_db=delta_short, delta_wide_db=delta_long, passes=passes)
    eligible = [arm for arm in arms if arms[arm]['passes']]
    best = max(eligible,key=lambda arm: arms[arm]['delta_wide_db']['all'],default=None)
    return dict(original=dict(short=original_short,wide=original_long), arms=arms, selected=best,
                cameras_sha256=base_wide['camera_manifest_sha256'],
                rule=dict(short_max_regression_db=SHORT_PSNR_TOLERANCE, long_min_gain_db=WIDE_PSNR_MIN_GAIN,
                          extrapolation_min_gain_db=0))


def short_groups(rows):
    return {domain: scores({i:r for i,r in rows.items() if i[0].startswith('Town') == (domain=='eventscape')})
            for domain in ('dsec','eventscape')}


def long_groups(rows):
    return {group: wide_metrics([r for k,r in rows.items() if group=='all' or k[-1]>50])
            for group in ('all','extrapolation')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','train'))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase), indent=2, allow_nan=False))
