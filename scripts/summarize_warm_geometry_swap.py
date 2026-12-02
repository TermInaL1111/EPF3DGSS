"""Audit the learned geometry substitutions and summarize paired NVS deltas."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from summarize_warm_geometry_wide import METRICS, read


ARMS = ('epf_predicted', 'epf_warm_pose', 'epf_warm_depth',
        'epf_warm_pose_depth', 'epf_warm_pose_depth_conf',
        'epf_warm_pose_depth_features', 'epf_warm_full')


def paired_geometry(original, refined, original_arm):
    rows = list(zip(original['rows'], refined['rows'], strict=True))
    metrics = {'absrel': -1, 'unscaled_absrel': -1, 'point_absrel': -1,
               'ate_m': -1, 'pose_auc20': 1}
    shifts = {key: [] for key in metrics}
    joint = 0
    for left, right in rows:
        for field in ('sequence', 'start', 'frames', 'labelled_pixels', 'scored_pixels', 'valid_pixels'):
            if left.get(field) != right.get(field):
                raise ValueError(f'Geometry cohort differs at {left["sequence"]}/{left["start"]} in {field}')
        base = left[original_arm]
        treatment = right['depth_with_rgb_teacher']
        for key, values in shifts.items():
            values.append(treatment[key] - base[key])
        joint += shifts['absrel'][-1] < 0 and shifts['ate_m'][-1] < 0
    return dict(windows=len(rows), joint_aligned_absrel_and_ate_improved=joint,
                metrics={key: dict(mean_delta=fmean(values),
                                   improved_windows=sum(metrics[key] * value > 0 for value in values))
                         for key, values in shifts.items()})


def index(report):
    rows = {(row['sequence'], tuple(row['sources']), row['target'], row['target_offset']): row
            for row in report['results']}
    if len(rows) != len(report['results']):
        raise ValueError('Repeated query in evaluation output')
    return rows


def summarize(directory, cameras, results):
    baseline = read(results / 'nvs_geometry_controls/dsec.json')
    candidate = read(results / 'warm_geometry_wide/depth_pose/dsec_wide.json')
    swaps = read(directory / 'dsec.json')
    camera_hash = sha256(cameras.read_bytes()).hexdigest()
    sources = (baseline, candidate, swaps)
    if any(source['camera_manifest_sha256'] != camera_hash for source in sources):
        raise ValueError('Camera manifest hash mismatch')
    if (swaps['weights_sha256'] != baseline['weights_sha256'] or
            swaps['geometry_swap_sha256'] != candidate['weights_sha256']):
        raise ValueError('Scene checkpoint hash mismatch')
    original_rows, refined_rows, rows = map(index, sources)
    manifest = read(cameras)
    expected = {(name, tuple(window['frames'][i] for i in manifest['source_offsets']),
                 window['frames'][offset], offset)
                for name, sequence in manifest['sequences'].items() for window in sequence['windows']
                for offset in manifest['target_offsets']}
    if len(expected) != 84 or any(source.keys() != expected for source in (original_rows, refined_rows, rows)):
        raise ValueError('All methods must match the 84 original queries')
    replay = {}
    for arm, source in (('epf_predicted', original_rows), ('epf_warm_full', refined_rows)):
        replay[arm] = {
            metric: max(abs(rows[key]['scores'][arm][metric] - source[key]['scores']['epf_predicted'][metric])
                        for key in expected) for metric in METRICS
        }
        if replay[arm]['psnr'] > 0.002 or any(replay[arm][metric] > 0.0002 for metric in METRICS[1:]):
            raise ValueError(f'{arm} replay differs from the standalone evaluation: {replay[arm]}')
    keys = sorted(expected)
    groups = {
        'all': keys,
        'interpolation': [key for key in keys if key[-1] < 50],
        'extrapolation': [key for key in keys if key[-1] > 50],
        'strict_holdout': [key for key in keys if not manifest['sequences'][key[0]]['used_as_validation']],
    }
    if [len(group) for group in groups.values()] != [84, 63, 21, 12]:
        raise ValueError('Unexpected query grouping')
    group_scores = {}
    for name, group in groups.items():
        original = ARMS[0]
        means = {arm: {metric: fmean(rows[key]['scores'][arm][metric] for key in group)
                       for metric in METRICS} for arm in ARMS}
        gains = {arm: sum(rows[key]['scores'][arm]['psnr'] > rows[key]['scores'][original]['psnr']
                          for key in group) for arm in ARMS}
        group_scores[name] = dict(queries=len(group), means=means, psnr_improved_queries=gains)
    geometry = {
        'dsec': paired_geometry(read(results / 'monocular_geometry/dsec_18frame.json'),
                                read(results / 'warm_geometry_dsec_207.json'), 'eventscape_realm'),
        'eventscape': paired_geometry(read(results / 'warm_geometry_refinement/eventscape_original_geometry.json'),
                                     read(results / 'warm_geometry_refinement/eventscape_geometry.json'), 'realm'),
    }
    return dict(camera_manifest_sha256=camera_hash,
                baseline_sha256=swaps['weights_sha256'], refined_sha256=swaps['geometry_swap_sha256'],
                replay_max_absolute_delta=replay, nvs=group_scores, paired_18_view_geometry=geometry)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'cameras', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = summarize(args.run, args.cameras, args.results)
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
