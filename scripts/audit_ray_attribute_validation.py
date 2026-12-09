"""Measure source appearance, footprint, pose and view interventions on fixed validation windows."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from audit_nvs_504 import METRICS, digest, read
from audit_nvs_holdout_rasters import verify_rasters
from audit_ray_heads import WORK
from audit_ray_lpips import texture
from audit_ray_resolution import short_queries
from summarize_depth_gauge import frames


MODES = ('aligned_source_color', 'half_axes', 'source_0', 'source_1')
ARMS = ('gray', 'supervised')


def wide_support(work, weight_hashes):
    folders = {arm: work / 'attribute_validation' / arm for arm in ARMS}
    outputs = {}
    camera = None
    for arm, folder in folders.items():
        report = read(folder / 'wide.json')
        original = read(work / f'{arm}_train/wide.json')
        assert report['weights_sha256'] == original['weights_sha256'] == weight_hashes[arm]
        if camera is None:
            camera = report['camera_manifest_sha256']
        assert report['camera_manifest_sha256'] == original['camera_manifest_sha256'] == camera
        expected = {frames(r): r for r in original['results']}
        observed = {frames(r): r for r in report['results']}
        assert expected.keys() == observed.keys() and len(expected) == len(report['results']) == 72
        for key, row in observed.items():
            for mode in ('epf_predicted', 'epf_zero'):
                for metric in METRICS:
                    assert abs(row['scores'][mode][metric] - expected[key]['scores'][mode][metric]) < .002
        outputs[arm] = observed
    assert outputs['gray'].keys() == outputs['supervised'].keys()
    results = []
    for key in outputs['gray']:
        support, errors, target = {}, {}, None
        for arm in ARMS:
            row = outputs[arm][key]
            item = row['query_rasters']
            payload = folders[arm] / item['file']
            assert digest(payload) == item['sha256']
            with np.load(payload, allow_pickle=False) as data:
                if target is None:
                    target = data['target']
                assert target.shape == (480, 640) and np.array_equal(target, data['target'])
                alpha, predicted = data['epf_predicted_alpha'], data['epf_predicted']
                assert alpha.shape == predicted.shape == target.shape
                assert np.isfinite(alpha).all() and np.isfinite(predicted).all()
                support[arm] = alpha >= .5
                errors[arm] = np.square(predicted - target)
                metrics = row['scores']['epf_predicted']
                assert abs(float((~support[arm]).mean()) - metrics['low_fraction']) < 1e-6
                assert abs(float(errors[arm].mean()) - metrics['low_mse'] - metrics['covered_mse']) < 1e-6
        gray, supervised = (support[arm] for arm in ARMS)
        partitions = {'both_covered': gray & supervised, 'gray_only': gray & ~supervised,
                      'supervised_only': supervised & ~gray, 'neither_covered': ~(gray | supervised)}
        terms = {label: {'pixel_fraction': float(mask.mean()),
                         **{arm: float((errors[arm] * mask).mean()) for arm in ARMS}}
                 for label, mask in partitions.items()}
        for arm in ARMS:
            assert abs(sum(v[arm] for v in terms.values()) - float(errors[arm].mean())) < 1e-6
        results.append(dict(sequence=key[0], sources=key[1], target=key[2], offset=key[3], terms=terms))
    means = {}
    for offset in (10, 25, 40, 60):
        group = [row['terms'] for row in results if row['offset'] == offset]
        assert len(group) == 18
        means[str(offset)] = {label: {k: fmean(row[label][k] for row in group)
                                     for k in values} for label, values in group[0].items()}
    return dict(camera_manifest_sha256=camera, terms='MSE terms weighted by full-image pixel count',
                means=means, rows=results)


def summarize(rows):
    result = {}
    for domain, expected in (('dsec', 27), ('eventscape', 117)):
        group = [r for r in rows if r['sequence'].startswith('Town') == (domain == 'eventscape')]
        assert len(group) == expected
        methods = {}
        for mode in ('matched', 'zero', *MODES):
            cases = [r['methods'][mode] for r in group]
            methods[mode] = {metric: fmean(case[metric] for case in cases) for metric in cases[0]}
        obs = [r['matched_source_raster'] for r in group]
        totals = {key: sum(sum(view[key]) for view in obs) for key in obs[0]}
        source_mse = totals['squared_error'] / totals['pixels']
        source_gradient = (totals['horizontal_absolute_error'] + totals['vertical_absolute_error']) / (
            totals['horizontal_pairs'] + totals['vertical_pairs'])
        result[domain] = dict(windows=expected, methods=methods,
                              source_psnr_pooled=float(-10 * np.log10(source_mse)),
                              source_gradient_mae=source_gradient,
                              labeled_gaussian_fraction=fmean(r['labeled_gaussian_fraction'] for r in group))
    return result


def audit(work):
    results, targets = {}, {}
    for arm in ARMS:
        train = work / f'{arm}_train'
        training, roster = short_queries(train, 'val_012000.json', 144)
        weights = train / 'step_012000.pt'
        arms = {}
        for pose in ('predicted', 'reference'):
            folder = work / 'attribute_validation' / arm / pose
            config = read(folder / 'config.json')
            assert config['validation_only'] and config['steps'] == 0 and config['image_size'] == 504
            assert config['ray_view_controls'] and config['report_source_raster']
            assert bool(config.get('reference_sources')) == (pose == 'reference')
            assert bool(config.get('known_source_intrinsics')) == (pose == 'predicted')
            assert Path(config['init_head']) == weights
            rows, keys = short_queries(folder, 'val_000000.json', 144)
            assert keys == roster
            per_window = []
            for key, row in rows.items():
                methods = {mode: {metric: row[f'{mode}_{metric}'] for metric in METRICS}
                           for mode in ('matched', 'zero')}
                assert set(row['render_attribute_controls']) == set(MODES)
                methods.update({mode: {metric: row['render_attribute_controls'][mode][metric] for metric in METRICS}
                                for mode in MODES})
                if pose == 'predicted':
                    assert all(abs(row[f'{mode}_{m}'] - training[key][f'{mode}_{m}']) < .002
                               for mode in ('matched', 'zero') for m in METRICS), (arm, key)
                target = verify_rasters(folder, row, methods, (480, 640))
                assert targets.setdefault(key, target) == target
                with np.load(folder / row['query_rasters']['file'], allow_pickle=False) as arrays:
                    gradient, highpass = texture(arrays['target'])
                    for mode, item in methods.items():
                        g, h = texture(arrays[mode])
                        item.update(gradient_ratio=float(g / gradient), highpass_ratio=float(h / highpass))
                        if mode != 'zero':
                            prefix = '' if mode == 'matched' else f'{mode}_'
                            item['alpha_covered_fraction'] = row[f'matched_{prefix}alpha_covered_fraction']
                per_window.append(dict(sequence=row['sequence'], frame=row['frame'],
                                       labeled_gaussian_fraction=row['matched_aligned_gray_gaussian_fraction'],
                                       matched_source_raster=row['matched_source_raster'], methods=methods))
            arms[pose] = dict(domains=summarize(per_window), rows=per_window)
        results[arm] = {'weight_sha256': digest(weights), 'poses': arms}
    return dict(arms=results, wide_support=wide_support(work, {k: v['weight_sha256'] for k, v in results.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(audit(args.work), indent=2, allow_nan=False))
