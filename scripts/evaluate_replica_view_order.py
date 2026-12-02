"""Check whether reversing source view order improves zero-shot Replica translation."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from evaluate_replica_epf import cohort, load_voxels, predict_trace_clips
from evaluate_tumvie_trajectory import append_clip
from event_dvlt import EventDVLT, load_scene_weights
from scripts.diagnose_replica_translation import local_steps
from scripts.review_inceventgs_archive import sim3_errors


def consensus(forward, reverse):
    rotations, directions, lengths = local_steps(forward)
    _, backwards, backward_lengths = local_steps(reverse)
    joint = directions + backwards
    joint_norm = np.linalg.norm(joint, axis=1)
    usable = (joint_norm > 1e-8) & (backward_lengths > 1e-8)
    unit = np.where(usable[:, None], joint / np.maximum(joint_norm, 1e-8)[:, None], directions)
    increments = np.einsum('fij,fj->fi', rotations, unit * lengths[:, None])
    updated = forward.copy()
    updated[1:, :3, 3] = forward[0, :3, 3] + increments.cumsum(axis=0)
    return updated


def score(poses, reference):
    errors, scale = sim3_errors(poses[:, :3, 3], reference[:, :3, 3])
    _, units, lengths = local_steps(poses)
    _, truth, reference_lengths = local_steps(reference)
    active = (reference_lengths >= .001) & (lengths > 1e-12)
    cosine = (units[active] * truth[active]).sum(axis=1).clip(-1, 1)
    signed = np.degrees(np.arccos(cosine))
    return dict(ate_m=float(np.sqrt(np.mean(np.square(errors)))), sim3_scale=float(scale),
                signed_median_deg=float(np.median(signed)), reversed_steps=int((signed > 90).sum()),
                signed_deg=signed.tolist(), valid_steps=active.tolist(), c2w=poses.tolist())


@torch.inference_mode()
def study(args):
    with args.weights.open('rb') as stream:
        weights_hash = file_digest(stream, 'sha256').hexdigest()
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    if f3:
        raise ValueError('Expected the no-F³ EPF checkpoint')
    results = {}
    for path in sorted(args.reference.glob('*/results.json')):
        scene = path.parent.name
        root = args.replica / scene
        archive = json.loads(path.read_text())
        config_file = args.configs / f'replica_{scene}.yaml'
        config = yaml.safe_load(config_file.read_text())
        times = np.loadtxt(root / 'poses_ts.txt')
        fit, _, _ = cohort(config, len(times))
        if archive['weights_sha256'] != weights_hash or archive['trajectory']['frames'] != fit[1:].tolist():
            raise ValueError(f'{scene}: forward model or timestamps differ from archive')
        stream = np.load(root / 'event_threshold_0.1/gray_events_data.npy', mmap_mode='r')
        raster = config['cam']
        voxels = load_voxels(stream, times, fit, (raster['W'], raster['H']))
        clock = perf_counter()
        forward = list(predict_trace_clips(model, voxels, fit[1:], steps))
        forward_seconds = perf_counter() - clock
        reverse = list(predict_trace_clips(model, voxels, fit[1:], steps, reverse_order=True))
        reverse_seconds = perf_counter() - clock - forward_seconds
        trajectories = dict(forward=None, consensus=None)
        for (start, predicted), (back_start, backward) in zip(forward, reverse, strict=True):
            if start != back_start:
                raise ValueError(f'{scene}: reversed context is not the same set of frames')
            for name, clip in (('forward', predicted), ('consensus', consensus(predicted, backward))):
                trajectories[name], _ = append_clip(trajectories[name], clip, start)
        reference = np.asarray(archive['trajectory']['reference_c2w'])
        arms = {name: score(poses, reference) for name, poses in trajectories.items()}
        if abs(arms['forward']['ate_m'] - archive['trajectory']['ate_m']) > .0001:
            raise ValueError(f'{scene}: forward baseline replay drifted')
        results[scene] = dict(frames=fit[1:].tolist(), arms=arms,
                              forward_seconds=forward_seconds, reverse_seconds=reverse_seconds)
        print(scene, {name: arm['ate_m'] for name, arm in arms.items()}, flush=True)
    if len(results) != 5:
        raise ValueError('Expected five Replica scenes')
    return dict(weights_sha256=weights_hash, results=results,
                protocol='same event packets, reversed source order; average unit directions in each source frame')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('replica', 'configs', 'assets', 'weights', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = study(args)
    with args.output.open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')
