"""Summarize frozen appearance and footprint interventions on the same 504 validation cameras."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest, index, read
from audit_nvs_pixel_attributes import WORK, compare_geometry


MODES = ('source_color', 'target_color', 'half_scale', 'target_color_half_scale')
METRICS = ('psnr', 'ssim', 'lpips_vgg')


def summarize(work):
    arms = {}
    for arm in ('control', 'pixel'):
        checkpoint = work / f'{arm}_train/step_012000.pt'
        previous = work / f'{arm}_train/val_012000.json'
        folder = work / 'attribute_validation' / arm
        record = read(folder / 'config.json')
        assert Path(record['init_head']) == checkpoint and record['validation_only'] and record['image_size'] == 504
        assert record['steps'] == 0 and record['render_source_color'] and record['render_attribute_controls']
        diagnostic = folder / 'val_000000.json'
        baseline, controlled = [index(read(path), 144) for path in (previous, diagnostic)]
        compare_geometry(baseline, controlled)
        assert max(abs(controlled[k][f'matched_{m}'] - baseline[k][f'matched_{m}'])
                   for k in baseline for m in METRICS) < .002
        domains = {}
        for domain in ('dsec', 'eventscape'):
            rows = [row for (name, _), row in controlled.items() if name.startswith('Town') == (domain == 'eventscape')]
            original = {m: fmean(row[f'matched_{m}'] for row in rows) for m in METRICS}
            interventions = {mode: {metric: fmean(row['render_attribute_controls'][mode][metric] for row in rows)
                                    for metric in METRICS} for mode in MODES}
            domains[domain] = dict(queries=len(rows), original=original, interventions=interventions,
                                   psnr_delta={mode: metrics['psnr'] - original['psnr']
                                               for mode, metrics in interventions.items()})
        arms[arm] = dict(weight_sha256=digest(checkpoint), reference_sha256=digest(previous),
                         records_sha256=digest(diagnostic), domains=domains)
    return dict(arms=arms, tags={'target_color': 'Query gray oracle', 'source_color': 'Reference source cameras and gray'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    options = parser.parse_args()
    print(json.dumps(summarize(options.work), indent=2, allow_nan=False))
