"""Recompute held-fixed Zurich query metrics for the ray layer swaps."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import digest, read
from audit_ray_heads import WORK
from summarize_depth_gauge import frames


def audit(path):
    report = read(path)
    expected = {arm: read(WORK / f'{arm}_train/wide.json') for arm in ('supervised', 'gray')}
    assert report['weights_sha256'] == expected['supervised']['weights_sha256']
    assert report['ray_layer_donor_sha256'] == expected['gray']['weights_sha256']
    assert all(run['camera_manifest_sha256'] == report['camera_manifest_sha256'] for run in expected.values())
    rows = {frames(r): r for r in report['results']}
    assert len(report['results']) == len(rows) == 72
    assert all(k[0].startswith('zurich_city_01_') for k in rows)
    for arm, old in expected.items():
        reference = {frames(r): r for r in old['results']}
        assert rows.keys() == reference.keys()
        suffix = '' if arm == 'supervised' else '_gray'
        for key, row in rows.items():
            for mode in ('epf_predicted', 'epf_zero'):
                assert all(abs(value - row['scores'][mode + suffix][metric]) < .002
                           for metric, value in reference[key]['scores'][mode].items())
    for row in rows.values():
        record = row['query_rasters']
        raster = path.parent / record['file']
        assert digest(raster) == record['sha256']
        with np.load(raster, allow_pickle=False) as raw:
            target = raw['target']
            assert target.shape == (480, 640)
            for label, metrics in row['scores'].items():
                rendered, alpha = raw[label], raw[f'{label}_alpha']
                assert rendered.shape == alpha.shape == target.shape
                err = np.square(rendered - target)
                score = float(-10 * np.log10(max(float(err.mean()), 1e-12)))
                low = alpha < .5
                assert abs(score - metrics['psnr']) < .002
                assert abs(float(low.mean()) - metrics['low_fraction']) < 1e-6
                assert abs(float((err * low).mean()) - metrics['low_mse']) < 1e-6
    scores = {}
    for label, group in [('wide', list(rows.values())), ('60', [r for key, r in rows.items() if key[-1] == 60])]:
        assert len(group) == (72 if label == 'wide' else 18)
        scores[label] = {mode: {metric: fmean(r['scores'][mode][metric] for r in group)
                                for metric in group[0]['scores'][mode]}
                         for mode in group[0]['scores'] if mode != 'epf_reference'}
    return dict(report_sha256=digest(path), camera_manifest_sha256=report['camera_manifest_sha256'],
                supervised_sha256=report['weights_sha256'], gray_sha256=report['ray_layer_donor_sha256'],
                scores=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.report), indent=2, allow_nan=False))
