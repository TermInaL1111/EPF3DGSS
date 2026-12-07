"""Lay out the first fixed held-out query from each domain on a common grayscale scale."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use('Agg')
from matplotlib import pyplot as plt


def visual_panel(archive, output):
    figure, axes = plt.subplots(2, 5, figsize=(14.2, 4.6), constrained_layout=True)
    labels = ('Target', '504 control · events', '504 pixel-first · events',
              '504 control · zero', '504 pixel-first · zero')
    for row_idx, (domain, label) in enumerate((('dsec', 'DSEC'), ('eventscape', 'EventScape'))):
        views = []
        records = []
        for arm in ('control', 'pixel'):
            folder = archive / f'{arm}_holdout'
            with Image.open(folder / f'preview_test_{domain}_{domain}.png') as image:
                views.append(np.split(np.asarray(image.convert('L')), 3, axis=1))
            rows = json.loads((folder/f'val_test_{domain}.json').read_text())
            records.append(rows[0])
        original, pixel = views
        first, second = records
        assert all(first[k] == second[k] for k in ('sequence', 'sources', 'target'))
        assert np.array_equal(original[0], pixel[0])
        values = (None, first['matched_psnr'], second['matched_psnr'], first['zero_psnr'], second['zero_psnr'])
        for col, (axis, raster, psnr) in enumerate(zip(
                axes[row_idx], (original[0], original[1], pixel[1], original[2], pixel[2]), values, strict=True)):
            axis.imshow(raster, cmap='gray', vmin=0, vmax=255)
            axis.set_axis_off()
            if row_idx == 0:
                axis.set_title(labels[col], fontsize=10)
            caption = f"{label}  {first['sequence']}  frame {first['target']}" if psnr is None else f'{psnr:.2f} dB'
            axis.text(.5, -.06, caption, transform=axis.transAxes, ha='center', va='top', fontsize=8, color='#333333')
    figure.savefig(output, dpi=170, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    visual_panel(args.archive, args.output)
