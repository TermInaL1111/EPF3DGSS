"""Report grayscale contrast and errors on the fixed MVSEC preview stack."""

import argparse
from pathlib import Path
from statistics import fmean
import json

import cv2
import numpy as np


ARMS = ('matched', 'zero', 'boundary_temporal_metric', 'boundary_temporal_metric_meters')


def gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image.astype(np.float64) / 255


def audit(path):
    rows = []
    for target_file in sorted(path.glob('*_target.png')):
        target = gray(target_file)
        x = cv2.Sobel(target, cv2.CV_64F, 1, 0)
        y = cv2.Sobel(target, cv2.CV_64F, 0, 1)
        magnitude = np.hypot(x, y)
        high_gradient = magnitude >= np.quantile(magnitude, .75)
        row = {'target': target_file.name, 'target_std': float(target.std()), 'arms': {}}
        for arm in ARMS:
            source = target_file.with_name(target_file.name.removesuffix('_target.png') + f'_{arm}.png')
            prediction = gray(source)
            if prediction.shape != target.shape:
                raise ValueError(f'Preview image shapes differ for {source}')
            squared = (prediction-target)**2
            row['arms'][arm] = dict(std=float(prediction.std()), mse_high_gradient=float(squared[high_gradient].mean()),
                                    mse_elsewhere=float(squared[~high_gradient].mean()))
        rows.append(row)
    if len(rows) != 9:
        raise ValueError('Expected three fixed preview frames from each of three MVSEC flights')
    means = {arm: {metric: fmean(row['arms'][arm][metric] for row in rows)
                   for metric in rows[0]['arms'][arm]} for arm in ARMS}
    return dict(windows=len(rows), scale='0–1 from archived 8-bit grayscale PNGs',
                target_gradient='top quartile of pixelwise Sobel magnitude in each target',
                target_mean_std=fmean(row['target_std'] for row in rows), means=means, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previews', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.previews), indent=2, allow_nan=False) + '\n')
