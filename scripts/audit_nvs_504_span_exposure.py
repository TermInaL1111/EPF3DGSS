"""Verify the matched 504 exposure-only training arms."""
import argparse
import json
from statistics import fmean
from pathlib import Path

import torch

from audit_nvs_504 import METRICS, ROOT, digest, index, read, scores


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
    return dict(steps=steps, window_count=count, weights_sha256=checkpoints, initial_sha256=digest(initial_path),
                span_training_steps=len(short), validation=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','train'))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase), indent=2, allow_nan=False))
