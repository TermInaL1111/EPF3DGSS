"""Recompute trained boundary variants on one fixed three-domain evaluation."""

import argparse
import json
from pathlib import Path

from summarize_metric_boundary_ablation import load, summarize

VARIANTS = {
    'global020': 'eventscape_metric_boundary',
    'weak': 'eventscape_metric_boundary_weak',
    'tiled': 'eventscape_metric_boundary_tiled',
}
LOSSES = {'global020': (0.20, 0.0), 'weak': (0.05, 0.0), 'tiled': (0.05, 0.20)}
DOMAINS = ('dsec', 'eventscape', 'mvsec')


def compare(runs, reference):
    protocol = None
    windows = {}
    variants = {}
    for name, folder in VARIANTS.items():
        run = runs / folder
        config = load(run / 'training/config.json')
        losses = config.pop('metric_weight'), config.pop('tile_weight', 0)
        if losses != LOSSES[name] or (protocol is not None and config != protocol):
            raise ValueError(f'Training order, frozen geometry or loss differs for {name}')
        protocol = config
        summary = summarize(run, reference, run / 'training/latest.pt')
        if summary != load(run / 'comparison.json'):
            raise ValueError(f'Stored summary differs for {name}')
        variants[name] = {'metric_weight': losses[0], 'tile_weight': losses[1], **summary}
        for domain in DOMAINS:
            depth_ids = [(row['sequence'], row['index']) for row in load(run / f'{domain}_depth.json')['rows']]
            if depth_ids != windows.setdefault(domain, depth_ids):
                raise ValueError(f'Depth cohort differs for {name}, {domain}')
    return variants


def plot(runs, output):
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    panels = {}
    for dataset in DOMAINS:
        views, ids = {}, {}
        for name, folder in VARIANTS.items():
            run = runs / folder
            if dataset == 'mvsec':
                row = load(run / 'mvsec_previews.json')[0]
                ids[name] = row['flight'], row['start']
                path = run / 'previews'
                labels = ('target', 'matched', 'zero', 'boundary_temporal_metric_meters')
                views[name] = [np.asarray(Image.open(path / f'{row["flight"]}_{row["start"]}_{label}.png')
                                          .convert('L')) for label in labels]
            else:
                path = run / 'render_dsec_eventscape'
                row = load(path / f'val_test_{dataset}.json')[0]
                ids[name] = row['sequence'], row['frame']
                image = np.asarray(Image.open(path / f'preview_test_{dataset}.png').convert('L'))
                columns = np.hsplit(image, 7)
                views[name] = [columns[index] for index in (0, 1, 2, 6)]
        target, original, zero, strong = views['global020']
        if len(set(ids.values())) != 1 or any(not np.array_equal(target, v[0]) for v in views.values()):
            raise ValueError(f'Render previews do not share a target for {dataset}')
        panels[dataset] = (target, original, strong, views['weak'][3], views['tiled'][3], zero)

    captions = ('Target', 'Original EPF', 'Global 0.20', 'Global 0.05', 'Global 0.05 + local', 'Zero events')
    fig, axes = plt.subplots(3, len(captions), figsize=(14, 5.8), layout='constrained')
    for i, dataset in enumerate(DOMAINS):
        for j, image in enumerate(panels[dataset]):
            ax = axes[i, j]
            ax.imshow(image, cmap='gray', vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(captions[j])
            if j == 0:
                ax.set_ylabel({'dsec': 'DSEC', 'eventscape': 'EventScape', 'mvsec': 'MVSEC'}[dataset])
    fig.savefig(output, dpi=140)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runs', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    results = compare(args.runs, args.reference)
    if args.figure:
        plot(args.runs, args.figure)
    with args.output.open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')
