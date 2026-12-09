"""Recompute held-fixed Zurich query metrics for the ray layer swaps."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import digest, read
from audit_ray_heads import WORK
from summarize_depth_gauge import frames


LAYER_MODES = {
    'supervised_both': '', 'gray_both': '_gray',
    'supervised_front_gray_far': '_supervised_front', 'gray_front_supervised_far': '_gray_front',
}


def coverage_intervention(raw, target, mode):
    original = raw[f'{mode}_alpha'] >= .5
    donor = raw[f'{mode}_gray_alpha'] >= .5
    partitions = {'both': original & donor, 'gray_only': donor & ~original,
                  'supervised_only': original & ~donor, 'neither': ~(original | donor)}
    report = {label: {'pixel_fraction': float(mask.mean()), 'arms': {}} for label, mask in partitions.items()}
    for arm, suffix in LAYER_MODES.items():
        rendered, covered = raw[mode + suffix], raw[f'{mode}{suffix}_alpha'] >= .5
        residual = np.square(rendered - target)
        for label, mask in partitions.items():
            report[label]['arms'][arm] = dict(covered_image_fraction=float((mask & covered).mean()),
                                              weighted_mse=float((residual * mask).mean(dtype=np.float64)))
    return report


def paired_layer_effects(rows, mode):
    def psnr(row, arm):
        return row['scores'][mode + LAYER_MODES[arm]]['psnr']

    differences = {'gray_front_with_supervised_far': ('gray_front_supervised_far', 'supervised_both'),
                   'gray_front_with_gray_far': ('gray_both', 'supervised_front_gray_far'),
                   'gray_far_with_supervised_front': ('supervised_front_gray_far', 'supervised_both'),
                   'gray_far_with_gray_front': ('gray_both', 'gray_front_supervised_far')}
    comparisons = {name: [psnr(row, candidate) - psnr(row, reference) for row in rows]
                   for name, (candidate, reference) in differences.items()}
    return {key: dict(mean_delta_db=fmean(values), improved_queries=sum(value > 0 for value in values))
            for key, values in comparisons.items()}


def audit(path):
    report = read(path)
    expected = {arm: read(WORK / f'{arm}_train/wide.json') for arm in ('supervised', 'gray')}
    assert report['weights_sha256'] == expected['supervised']['weights_sha256']
    assert report['ray_layer_donor_sha256'] == expected['gray']['weights_sha256']
    assert all(run['camera_manifest_sha256'] == report['camera_manifest_sha256'] for run in expected.values())
    rows = {frames(r): r for r in report['results']}
    assert len(report['results']) == len(rows) == 72
    assert all(k[0].startswith('zurich_city_01_') for k in rows)
    replay_errors = {}
    for arm, old in expected.items():
        reference = {frames(r): r for r in old['results']}
        assert rows.keys() == reference.keys()
        suffix = '' if arm == 'supervised' else '_gray'
        errors = []
        for key, row in rows.items():
            for mode in ('epf_predicted', 'epf_zero'):
                errors.extend(abs(value - row['scores'][mode + suffix][metric])
                              for metric, value in reference[key]['scores'][mode].items())
        replay_errors[arm] = max(errors)
        assert replay_errors[arm] < .002
    pixel_metrics = {}
    for key, row in rows.items():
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
            pixel_metrics[key] = {mode: coverage_intervention(raw, target, mode) for mode in ('epf_predicted', 'epf_zero')}
    scores, layer_effects, coverage = {}, {}, {}
    for label, group in [('wide', list(rows.values())), ('60', [r for key, r in rows.items() if key[-1] == 60])]:
        assert len(group) == (72 if label == 'wide' else 18)
        scores[label] = {mode: {metric: fmean(r['scores'][mode][metric] for r in group)
                                for metric in group[0]['scores'][mode]}
                         for mode in group[0]['scores'] if mode != 'epf_reference'}
        layer_effects[label] = {mode: paired_layer_effects(group, mode) for mode in ('epf_predicted', 'epf_zero')}
        coverage[label] = {}
        for mode in ('epf_predicted', 'epf_zero'):
            partitions = [pixel_metrics[frames(row)][mode] for row in group]
            coverage[label][mode] = {}
            for name in partitions[0]:
                arms = {arm: {metric: fmean(p[name]['arms'][arm][metric] for p in partitions)
                              for metric in ('covered_image_fraction', 'weighted_mse')}
                        for arm in LAYER_MODES}
                coverage[label][mode][name] = dict(
                    pixel_fraction=fmean(p[name]['pixel_fraction'] for p in partitions), arms=arms)
    return dict(report_sha256=digest(path), camera_manifest_sha256=report['camera_manifest_sha256'],
                supervised_sha256=report['weights_sha256'], gray_sha256=report['ray_layer_donor_sha256'],
                scores=scores, parent_max_absolute_error=replay_errors,
                paired_layer_effects=layer_effects, fixed_parent_coverage=coverage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.report), indent=2, allow_nan=False))
