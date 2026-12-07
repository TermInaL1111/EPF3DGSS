"""Decompose saved NVS squared error into frame, block, and within-block variation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np


COMPONENTS = ('frame_bias', 'block_variation', 'within_block')
MODES = ('matched', 'zero')


def decompose(prediction, target):
    error = prediction.astype(np.float64) - target
    height, width = error.shape
    tiles = error.reshape(height // 8, 8, width // 8, 8)
    mean_error = tiles.mean(axis=(1, 3))
    return (float(error.mean() ** 2), float(mean_error.var()),
            float(np.square(tiles - mean_error[:, None, :, None]).mean()))


def audit(root):
    results = {}
    for domain, count in (('dsec', 21), ('eventscape', 463)):
        records = {}
        for arm in ('control', 'pixel'):
            folder = root / arm
            rows = json.loads((folder / f'val_test_{domain}.json').read_text())
            assert len(rows) == count
            values = {mode: [] for mode in MODES}
            for row in rows:
                with np.load(folder / row['query_rasters']['file'], allow_pickle=False) as rasters:
                    target = rasters['target']
                    for mode in MODES:
                        parts = decompose(rasters[mode], target)
                        assert abs(-10 * np.log10(max(sum(parts), 1e-12)) - row[f'{mode}_psnr']) < .002
                        values[mode].append(parts)
            records[arm] = {mode: dict(zip(COMPONENTS, map(fmean, zip(*items)), strict=True))
                            for mode, items in values.items()}
        effects = {
            mode: {key: records['control'][mode][key] - records['pixel'][mode][key] for key in COMPONENTS}
            for mode in MODES
        }
        results[domain] = dict(queries=count, mean_mse_components=records, reduction=effects)
    return dict(block_size=8, replay_audit_sha256=sha256((root / 'audit.json').read_bytes()).hexdigest(),
                results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.replay), indent=2, allow_nan=False))
