"""Validate a paired comparison report against its archived float renders on CPU."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
import torch

from evaluate_inceventgs_pair import hash_file, score_views
from image_metrics import PerceptualMetrics


@torch.inference_mode()
def recompute(report, payload):
    record = json.loads(report.read_text())
    if hash_file(payload) != record['float_renders']['sha256']:
        raise ValueError('Render payload checksum does not match the report')
    perceptual = PerceptualMetrics('cpu')
    verified = {}
    with np.load(payload, allow_pickle=False) as data:
        target = torch.from_numpy(data['target'])
        for method in record['metrics']:
            rows, metrics, _, _ = score_views(torch.from_numpy(data[method]), target, perceptual)
            pairs = [(metrics, record['metrics'][method]['metrics'])]
            pairs.extend((row, original['scores'][method])
                         for row,original in zip(rows,record['results'],strict=True))
            for measured,expected in pairs:
                for mode,values in measured.items():
                    for key,value in values.items():
                        if abs(value-expected[mode][key]) > .0002:
                            raise ValueError(f'{method} {mode} {key} differs from the archived score')
            verified[method] = metrics
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--renders', type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = recompute(args.report, args.renders or args.report.with_suffix('.npz'))
    print(json.dumps(result, indent=2))
