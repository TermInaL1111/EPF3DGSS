"""Recompute Sim(3) ATE from the previous IncEventGS reproduction archive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np


def sim3_errors(prediction, reference):
    prediction = prediction - prediction.mean(axis=0)
    reference = reference - reference.mean(axis=0)
    left, singular, right = np.linalg.svd(reference.T @ prediction)
    signs = np.array([1, 1, np.linalg.det(left @ right)])
    rotation = (left * signs) @ right
    scale = (signs * singular).sum() / np.square(prediction).sum()
    return np.linalg.norm(scale * prediction @ rotation.T - reference, axis=1), float(scale)


def review(archive, epf):
    commit = subprocess.check_output(['git', '-C', str(archive), 'rev-parse', 'HEAD'], text=True).strip()
    scenes = {}
    for scene in ('office0', 'room2', 'mocap-desk', 'mocap-desk2'):
        source = archive / 'results' / scene
        paths = [source / 'global_BA' / f'{role}_kitti.txt' for role in ('est', 'gt')]
        poses = [np.loadtxt(path).reshape(-1, 3, 4)[:, :, 3] for path in paths]
        errors, scale = sim3_errors(*poses)
        result = dict(frames_scored=len(errors), inceventgs_ate_m=float(np.sqrt(np.mean(errors**2))),
                      inceventgs_alignment_scale=scale, inceventgs_errors_m=errors.tolist(),
                      pose_sources={path.relative_to(archive).as_posix(): sha256(path.read_bytes()).hexdigest()
                                    for path in paths})
        if scene.startswith('mocap-'):
            local = json.loads((epf / f'{scene}.json').read_text())
            reference = np.array(local['pose_reference'])[1:, :3, 3]
            prediction = np.array(local['pose_prediction'])[1:, :3, 3]
            residuals, reference_scale = sim3_errors(poses[1], reference)
            if residuals.max() > 1e-6 or abs(reference_scale - 1.0) > 1e-6:
                raise ValueError(f'{scene}: archived reference differs from the local 39-frame suffix')
            epf_errors, epf_scale = sim3_errors(prediction, reference)
            result.update(frames=local['frames'][1:], timestamps_us=local['timestamps_us'][1:],
                          reference_max_residual_m=float(residuals.max()),
                          reference_scale=reference_scale, epf_ate_m=float(np.sqrt(np.mean(epf_errors**2))),
                          epf_errors_m=epf_errors.tolist(), epf_alignment_scale=epf_scale)
        else:
            result['archived_nvs'] = {p.stem: p.read_text().strip() for p in sorted((source / 'eval').glob('*.txt'))}
        scenes[scene] = result
    return dict(source_repo='https://github.com/TermInaL1111/incevent3dgs-result', source_commit=commit,
                pose_protocol='position RMSE after one Sim(3) fit per trajectory, in meters', scenes=scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'epf', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(review(args.archive, args.epf), indent=2, allow_nan=False) + '\n')
