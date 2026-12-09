"""Recompute local Replica ATE against the same 49 reference poses per scene."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from review_inceventgs_archive import sim3_errors
from write_replica_e2egs_table import SCENES


def read_json(path, hashes):
    raw = path.read_bytes()
    hashes[path.name] = sha256(raw).hexdigest()
    return json.loads(raw)


def audit(official, epf):
    scenes = {}
    for name in SCENES:
        reproduction = official / name / 'reproduction'
        input_hashes = {}
        cohort = read_json(official / name / 'cohort.json', input_hashes)
        archived = read_json(reproduction / 'scores.json', input_hashes)['trajectory']
        epf_trace = read_json(epf / 'supervised' / name / 'results.json', input_hashes)['trajectory']
        frames = cohort['train_frames'][1:]
        if frames != epf_trace['frames'] or len(frames) != archived['frames'] or len(frames) != 49:
            raise ValueError(f'{name}: the tracked frame cohorts differ')
        poses = {}
        for role in ('est', 'gt'):
            filename = archived['files'][role]
            path = reproduction / 'event_only' / 'global_BA' / filename
            input_hashes[filename] = sha256(path.read_bytes()).hexdigest()
            if input_hashes[filename] != archived['sha256'][role]:
                raise ValueError(f'{path}: pose hash differs from the original reproduction')
            poses[role] = np.loadtxt(path).reshape(49, 3, 4)
        reference = np.asarray(epf_trace['reference_c2w'])[:, :3, :]
        discrepancy = float(np.abs(reference - poses['gt']).max())
        if discrepancy > 1e-6:
            raise ValueError(f'{name}: reference camera matrices differ by {discrepancy:g}')
        errors = {}
        for label, prediction, original_ate in (
                ('inceventgs_local', poses['est'], archived['ate_m']),
                ('epf_504_supervised', np.asarray(epf_trace['predicted_c2w'])[:, :3, :], epf_trace['ate_m'])):
            residuals, scale = sim3_errors(prediction[:, :, 3], reference[:, :, 3])
            ate = float(np.sqrt(np.mean(np.square(residuals))))
            if abs(ate - original_ate) > 1e-6:
                raise ValueError(f'{name}/{label}: did not reproduce the stored ATE')
            errors[label] = dict(ate_cm=100 * ate, sim3_scale=scale, errors_cm=(100 * residuals).tolist())
        scenes[name] = dict(frames=frames, timestamps_seconds=epf_trace['timestamps_seconds'],
                            max_reference_matrix_entry_difference=discrepancy,
                            input_sha256=input_hashes, methods=errors)
    means = {label: fmean(s['methods'][label]['ate_cm'] for s in scenes.values())
             for label in ('inceventgs_local', 'epf_504_supervised')}
    return dict(metric='position RMSE in cm after one per-scene Sim(3) fit per method',
                scene_equal_mean_ate_cm=means, scenes=scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('official', 'epf', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.official, args.epf), indent=2, allow_nan=False) + '\n')
