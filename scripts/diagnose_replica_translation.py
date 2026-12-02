"""Isolate direction and step length effects on Replica trajectory ATE."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.review_inceventgs_archive import sim3_errors


def local_steps(poses):
    rotations = poses[:-1, :3, :3]
    vectors = np.einsum('fij,fi->fj', rotations, np.diff(poses[:, :3, 3], axis=0))
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / np.maximum(lengths, 1e-12)[:, None]
    return rotations, directions, lengths


def evaluate_scene(result):
    saved = result['trajectory']
    predicted = np.asarray(saved['predicted_c2w'])
    reference = np.asarray(saved['reference_c2w'])
    rotations, direction, length = local_steps(predicted)
    _, ref_direction, ref_length = local_steps(reference)
    supported = (ref_length >= .001) & (length > 1e-12)
    reverse = supported & (np.sum(direction * ref_direction, axis=1) < 0)
    corrected_sign = np.where(reverse[:, None], -direction, direction)
    corrected_direction = np.where(supported[:, None], ref_direction, direction)
    # Put reference step lengths in the original prediction's arbitrary gauge.
    gauge = length.sum() / ref_length.sum()
    corrected_length = np.where(supported, gauge * ref_length, length)
    arms = dict(
        original=(direction, length),
        reference_sign=(corrected_sign, length),
        reference_direction=(corrected_direction, length),
        reference_length=(direction, corrected_length),
        reference_direction_and_length=(corrected_direction, corrected_length),
    )
    report = {}
    for arm, (directions, lengths) in arms.items():
        world_steps = np.einsum('fij,fj->fi', rotations, directions * lengths[:, None])
        path = predicted[0, :3, 3] + np.vstack((np.zeros(3), world_steps.cumsum(axis=0)))
        errors, scale = sim3_errors(path, reference[:, :3, 3])
        report[arm] = dict(ate_m=float(np.sqrt(np.mean(np.square(errors)))),
                           sim3_scale=float(scale), centers=path.tolist(), errors_m=errors.tolist())
        if arm == 'original':
            if (not np.allclose(path, predicted[:, :3, 3], atol=1e-7)
                    or not np.isclose(report[arm]['ate_m'], saved['ate_m'], atol=1e-8)):
                raise ValueError('The recomposed trajectory differs from its archived baseline')
    return dict(frames=saved['frames'], supported_steps=int(supported.sum()),
                reversed_steps=int(reverse.sum()), arms=report)


def study(root):
    scenes = {}
    for path in sorted(root.glob('*/results.json')):
        scenes[path.parent.name] = evaluate_scene(json.loads(path.read_text()))
    if set(scenes) != {'office0', 'office2', 'office3', 'room0', 'room2'}:
        raise ValueError('Replica requires the five fixed official scenes')
    return dict(protocol='reference interventions only; retain predicted rotations; one Sim(3) per run',
                reference_motion_floor_m=.001, results=scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('epf', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        json.dump(study(args.epf), stream, indent=2, allow_nan=False)
        stream.write('\n')
