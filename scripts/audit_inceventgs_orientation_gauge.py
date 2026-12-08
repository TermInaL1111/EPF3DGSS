"""Compare center-only and source-orientation gauges on fixed Zurich queries."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import digest, read
from audit_nvs_pixel_attributes import WORK
from audit_pixel_inceventgs_pair import CLIPS as HOLDOUT_CLIPS, KEYS
from evaluate_inceventgs_pair import orientation_similarity, query_in_method_frame


CLIPS = ('dsec_zurich_01_a_2', 'dsec_zurich_01_b_2', 'dsec_zurich_city_01_c_2')


def angle_errors(reference, prediction, rotation):
    relative = reference[:, :3, :3].transpose(0, 2, 1) @ rotation @ prediction[:, :3, :3]
    cosines = (np.trace(relative, axis1=1, axis2=2) - 1) * .5
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def audit(low, high, holdout=False):
    clips = HOLDOUT_CLIPS if holdout else CLIPS
    folder = 'inceventgs_gauge_holdout' if holdout else 'inceventgs_gauge_validation'
    arms = ('epf', 'epf_zero', 'epf_orientation_gauge', 'epf_zero_orientation_gauge')
    if holdout:
        arms += ('inceventgs', 'inceventgs_orientation_gauge')
    results = {}
    for clip in clips:
        reports = {width: read(work/folder/f'{clip}.json')
                   for width, work in ((224, low), (504, high))}
        assert all(reports[224][key] == reports[504][key]
                   for key in (*KEYS, 'source_poses_reference'))
        reference = np.asarray(reports[504]['source_poses_reference'])
        queries = {width: [row['query_c2w'] for row in report['results']]
                   for width, report in reports.items()}
        assert queries[224] == queries[504] and len(queries[504]) == 4
        target = None
        scores = {}
        for width, report in reports.items():
            work = low if width == 224 else high
            assert report['epf_weights_sha256'] == read(work/'validation_audit.json')['pixel']['sha256']
            raster = report['float_renders']
            path = Path(raster['path'])
            assert digest(path) == raster['sha256']
            with np.load(path, allow_pickle=False) as renders:
                if target is None:
                    target = renders['target']
                assert np.array_equal(target, renders['target'])
                for arm in arms:
                    mse = np.square(renders[arm] - target.astype(np.float32)/255).mean(axis=(1, 2))
                    assert np.allclose(-10 * np.log10(np.maximum(mse, 1e-12)), [
                        row['scores'][arm]['direct']['psnr'] for row in report['results']], atol=.002, rtol=0)
            original = report['metrics']['epf']
            variant = report['metrics']['epf_orientation_gauge']
            predicted = np.asarray(original['source_pose_prediction'])
            assert original['source_pose_prediction'] == variant['source_pose_prediction']
            scale, rotation, shift, _ = orientation_similarity(predicted, reference)
            assert np.allclose(scale, variant['source_scale'])
            assert np.allclose(rotation, variant['source_rotation'])
            assert np.allclose(shift, variant['source_translation'])
            expected = query_in_method_frame(np.asarray(queries[width]), rotation, shift, scale)
            for query, row in zip(expected, report['results'], strict=True):
                for extra in ('', '_orientation_gauge'):
                    assert (row['scores']['epf'+extra]['query_in_model_frame'] ==
                            row['scores']['epf_zero'+extra]['query_in_model_frame'])
                assert np.allclose(query, row['scores']['epf_orientation_gauge']['query_in_model_frame'])
            if holdout:
                registered = read(work/'inceventgs_pair_holdout'/'pixel'/f'{clip}.json')
                assert all(report[key] == registered[key] for key in KEYS)
                registered_query = [item['query_c2w'] for item in registered['results']]
                assert queries[width] == registered_query
                for method in ('inceventgs', 'epf', 'epf_zero'):
                    for mode in ('direct', 'log_affine'):
                        observed = report['metrics'][method]['metrics'][mode]['psnr']
                        assert abs(observed - registered['metrics'][method]['metrics'][mode]['psnr']) < .02
                inc = report['metrics']['inceventgs']
                inc_oriented = report['metrics']['inceventgs_orientation_gauge']
                inc_predicted = np.asarray(inc['source_pose_prediction'])
                assert inc['source_pose_prediction'] == inc_oriented['source_pose_prediction']
                alignment = orientation_similarity(inc_predicted, reference)
                aligned = query_in_method_frame(np.asarray(queries[width]), alignment[1], alignment[2], alignment[0])
                assert np.allclose(aligned, [r['scores']['inceventgs_orientation_gauge']['query_in_model_frame']
                                             for r in report['results']])
            scores[width] = {
                'weights_sha256': report['epf_weights_sha256'],
                'target_frames': [row['frame_id'] for row in report['results']],
                'mean_orientation_error_deg': {
                    name: float(angle_errors(reference, predicted, np.asarray(method['source_rotation'])).mean())
                    for name, method in (('center', original), ('orientation', variant))
                },
                'scores': {name: {field: report['metrics'][name][field]
                                  for field in ('metrics', 'brightness', 'ate_m', 'source_scale')}
                           for name in arms},
            }
        results[clip] = scores
    cohorts = {'dsec': [name for name in clips if name.startswith('dsec_')]}
    if holdout:
        cohorts['eventscape'] = [name for name in clips if name.startswith('eventscape_')]
    averages = {
        domain: {
            width: {arm: {mode: fmean(results[clip][width]['scores'][arm]['metrics'][mode]['psnr']
                                      for clip in names) for mode in ('direct', 'log_affine')} for arm in arms}
            for width in (224, 504)}
        for domain, names in cohorts.items()}
    report = {'clips': results, 'mean_psnr': averages}
    if holdout:
        report['caption'] = '严格留出以拟合前缀的源朝向配准。DSEC Thun 4 个未来查询，EventScape 8 个。'
        report['domains'] = {
            domain: {
                mode: {
                    'IncEventGS': aggregate(results, names, 504, 'inceventgs_orientation_gauge', mode),
                    **{f'{width} pixel': aggregate(results, names, width, 'epf_orientation_gauge', mode)
                       for width in (224, 504)},
                }
                for mode in ('direct', 'log_affine')
            }
            for domain, names in cohorts.items()}
    return report


def aggregate(results, names, width, arm, mode):
    metrics = [results[name][width]['scores'][arm]['metrics'][mode] for name in names]
    return {key: fmean(item[key] for item in metrics) for key in metrics[0]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--low', type=Path, default=WORK.parent/'nvs_head_224_1207')
    parser.add_argument('--high', type=Path, default=WORK)
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.low, args.high, args.holdout), indent=2, allow_nan=False))
