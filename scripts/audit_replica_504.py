"""Recompute and verify the paired five-scene Replica evaluation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

from write_replica_e2egs_table import SCENES


ARMS = ('direct_grayscale', 'log_affine_grayscale')
METRICS = ('psnr', 'ssim', 'lpips_alex', 'lpips_vgg')
INPUTS = ('config_sha256', 'timestamp_sha256', 'reference_pose_sha256', 'events_sha256',
          'resolution', 'upstream_fit_frames', 'source_event_window_ms', 'target_camera', 'source_policy')
QUERY = ('target_frame', 'source_frames', 'target_seconds', 'source_seconds')
MODELS = {'baseline_224': (224, None), 'supervised': (504, 'ray_joint'), 'gray': (504, 'ray_gray')}
CONTINUATIONS = {'spatial_control': (504, 'ray_joint_feedback_spatial'),
                 'predicted_far': (504, 'ray_joint')}


def query_cohort(report):
    return [tuple(row[key] for key in QUERY) for row in report['rows']]


def audit(baseline, run, models=MODELS):
    selected = {}
    for label, (width, head) in models.items():
        scenes, checkpoints = {}, set()
        for scene in SCENES:
            reference = json.loads((baseline / scene / 'results.json').read_bytes())
            path = (baseline if head is None else run / label) / scene / 'results.json'
            raw = path.read_bytes()
            report = json.loads(raw)
            cohort = query_cohort(report)
            frames = [query[0] for query in cohort]
            trajectory = report['trajectory']
            if (report['scene'] != scene or report['method'] != 'EPF zero-shot'
                    or report.get('input_events', 'real') != 'real' or report.get('head') != head
                    or report.get('model_input_size', [224, 168]) != [width, width * 3 // 4]
                    or any(report[key] != reference[key] for key in INPUTS)
                    or len(frames) != 49 or frames != sorted(set(frames)) or cohort != query_cohort(reference)
                    or any(trajectory[key] != reference['trajectory'][key]
                           for key in ('frames', 'timestamps_seconds', 'reference_c2w'))):
                raise ValueError(f'{path}: mismatched protocol, model, or frame cohort')
            scores = {arm: {key: fmean(row[arm][key] for row in report['rows']) for key in METRICS}
                      for arm in ARMS}
            if any(abs(scores[arm][key] - report['scores'][arm][key]) > 1e-9
                   for arm in ARMS for key in METRICS):
                raise ValueError(f'{path}: stored NVS means differ from query rows')
            errors = trajectory['errors_m']
            ate_cm = 100 * fmean(error ** 2 for error in errors) ** .5
            if len(errors) != 49 or abs(ate_cm - 100 * trajectory['ate_m']) > 1e-9:
                raise ValueError(f'{path}: stored ATE differs from the 49 aligned position errors')
            checkpoints.add(report['weights_sha256'])
            scenes[scene] = dict(scores=scores, sim3_ate_cm=ate_cm,
                                 forward_render_median_s=median(row['forward_render_seconds'] for row in report['rows']),
                                 report_sha256=sha256(raw).hexdigest())
        if len(checkpoints) != 1:
            raise ValueError(f'{label}: expected a single checkpoint across all scenes')
        means = {arm: {key: fmean(row['scores'][arm][key] for row in scenes.values()) for key in METRICS}
                 for arm in ARMS}
        selected[label] = dict(model_input_size=[width, width * 3 // 4], head=head,
                               checkpoint_sha256=checkpoints.pop(), scenes=scenes, nvs_mean=means,
                               sim3_ate_scene_mean_cm=fmean(row['sim3_ate_cm'] for row in scenes.values()))
    return dict(queries_per_scene=49, scene_count=len(SCENES), models=selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--continuations', action='store_true',
                        help='Audit the two later 504 checkpoints that passed DSEC/EventScape validation')
    args = parser.parse_args()
    metrics = audit(args.baseline, args.run, CONTINUATIONS if args.continuations else MODELS)
    (args.run / 'summary.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
