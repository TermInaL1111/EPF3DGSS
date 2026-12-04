"""Check source accounting and compare frozen source and query image quality."""

import argparse
import json
from math import log10
from pathlib import Path
from statistics import fmean

from select_geometry_interpolation import digest
from summarize_depth_gauge import DOMAINS
from summarize_event_exposure import short_report
from summarize_visibility_fusion import indexed, read_json


SUPPORT = ('pixels', 'horizontal_pairs', 'vertical_pairs')
MODES = ('matched', 'zero')


def metrics(rows, mode):
    views = [item for row in rows for item in zip(
        row[f'{mode}_source_raster']['pixels'], row[f'{mode}_source_raster']['squared_error'], strict=True)
             if item[0] > 0]
    if not views:
        raise ValueError('No paired source gray pixels')
    aggregated = {}
    for dimension in ('horizontal', 'vertical'):
        pairs = sum(sum(row[f'{mode}_source_raster'][f'{dimension}_pairs']) for row in rows)
        loss = sum(sum(row[f'{mode}_source_raster'][f'{dimension}_absolute_error']) for row in rows)
        if not pairs:
            raise ValueError('No paired source gradients')
        aggregated[f'{dimension}_pairs'] = pairs
        aggregated[f'{dimension}_gradient_mae'] = loss / pairs
    return dict(queries=len(rows), labelled_views=len(views), labelled_pixels=sum(n for n, _ in views),
                source_psnr=fmean(-10 * log10(max(err / n, 1e-12)) for n, err in views),
                source_psnr_pooled=-10 * log10(max(sum(err for _, err in views) / sum(n for n, _ in views), 1e-12)),
                query_psnr=fmean(row[f'{mode}_psnr'] for row in rows), **aggregated)


def summarize(work, results, step):
    original_path = results / 'warm_geometry_interpolation/original/val_000000.json'
    reference = indexed(read_json(original_path), 'sequence', 'frame')
    n = 2 if step == 24 else 144
    baseline = None
    auditable = {}
    for arm in ('original', 'query', 'aligned'):
        folder = work / f'details_{step}' / arm / 'evaluation'
        config = read_json(folder / 'config.json')
        weight_path = Path(config['init_head'])
        if (config['steps'] or not config['known_source_intrinsics'] or not config['report_source_raster']
                or not config['validation_only']
                or arm != 'original' and weight_path.name != f'step_{step:06d}.pt'):
            raise ValueError(f'{arm}: fixed source diagnosis protocol changed')
        records = folder / 'val_000000.json'
        rows = indexed(read_json(records), 'sequence', 'frame')
        expected = ({key: reference[key] for key in rows} if step == 24 else reference)
        short_report(rows, expected, n)
        if arm == 'original':
            baseline = rows
            if any(abs(row[f'{mode}_psnr'] - expected[key][f'{mode}_psnr']) > .002
                   for key, row in rows.items() for mode in MODES):
                raise ValueError('Original query raster did not replay')
        short_report(rows, baseline, n)
        for key, row in rows.items():
            source = baseline[key]['matched_source_raster']
            if any(row[f'{mode}_source_raster'][metric] != source[metric] for mode in MODES for metric in SUPPORT):
                raise ValueError(f'{arm}/{key}: source pixel or gradient support changed')
        stats = {
            name: {mode: metrics([row for key, row in rows.items()
                                  if key[0].startswith('Town') == (name == 'eventscape')], mode) for mode in MODES}
            for name in DOMAINS
        }
        auditable[arm] = dict(weight_sha256=digest(weight_path), report_sha256=digest(records), metrics=stats)
    return dict(stage=step, validation_queries=n, baseline_sha256=digest(original_path), arms=auditable)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int, choices=(24, 4000, 8000, 12000))
    for name in ('work', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = summarize(args.work, args.results, args.step)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
