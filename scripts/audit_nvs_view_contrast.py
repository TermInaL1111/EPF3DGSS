"""Decompose the verified scene-wide log-affine slope on Zurich validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_nvs_504 import digest, read
from audit_nvs_pixel_attributes import WORK


def log_gray(bytes_):
    return np.log((bytes_.astype(np.float64) / 255) ** 2.2 + .1)


def decompose(prediction, target):
    x = log_gray((np.clip(prediction, 0, 1) * 255).astype(np.uint8))
    y = log_gray(target)
    x -= x.mean()
    y -= y.mean()
    block = 16
    count, height, width = x.shape
    shape = count, height // block, block, width // block, block
    x, y = x.reshape(shape), y.reshape(shape)
    xmean, ymean = (a.mean(axis=(2, 4), keepdims=True) for a in (x, y))
    xframe, yframe = (a.mean(axis=(1, 3), keepdims=True) for a in (xmean, ymean))
    pairs = {
        'between_frame_means': (xframe, yframe),
        'between_16px_blocks_within_frame': (xmean - xframe, ymean - yframe),
        'within_16px_blocks': (x - xmean, y - ymean),
    }
    variance = float(np.mean(x*x))
    components = {
        key: {'covariance': float(np.mean(a*b)), 'slope_contribution': float(np.mean(a*b))/max(variance, 1e-14)}
        for key, (a, b) in pairs.items()
    }
    slope = float(np.mean(x*y)) / max(variance, 1e-14)
    assert abs(sum(row['slope_contribution'] for row in components.values()) - slope) < 1e-10
    return {'slope': slope, 'prediction_log_variance': variance, 'components': components}


def audit(work):
    groups = {
        'inceventgs_view_validation': ('13', '7', '4'),
        'inceventgs_view_validation_extended': ('27', '13', '4'),
    }
    clips = {}
    for group, counts in groups.items():
        for count in counts:
            for path in sorted((work/group/count).glob('*.json')):
                report = read(path)
                record = report['float_renders']
                raster = Path(record['path'])
                assert digest(raster) == record['sha256']
                with np.load(raster, allow_pickle=False) as views:
                    arms = {key: decompose(views[key], views['target'])
                            for key in ('epf', 'epf_zero')}
                for key, arm in arms.items():
                    fitted = report['metrics'][key]['brightness']['slope']
                    assert abs(arm['slope'] - fitted) < 1e-9
                clips.setdefault(path.stem, {})[count] = {
                    'raster_sha256': record['sha256'], 'arms': arms}
    assert len(clips) == 3 and all(len(clip) == 3 for clip in clips.values())
    return clips


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    args = parser.parse_args()
    print(json.dumps(audit(args.work), indent=2, allow_nan=False))
