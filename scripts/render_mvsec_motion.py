"""Render the fixed 72 MVSEC windows with frozen Gaussians and adapted motion."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import h5py
import torch

from dsec_metric_readout import metric_features
from dvlt_real_transfer import image_scores
from event_dvlt import EventDVLT, load_scene_weights, voxelize
from image_metrics import PerceptualMetrics
from mvsec_transfer import calibration, flight_windows, write_gray_preview
from scripts.collect_motion_readout import digest, load
from scripts.fit_motion_readout import ResidualDirection


def refine(model, elapsed, *, use_step):
    def correct(events, depth, confidence, relative):
        with torch.autocast('cuda', enabled=False):
            features = metric_features(events.float(), depth, confidence, relative, elapsed)
            direction, correction = model.predict(features.float())
            length = relative[:, 1, :3, 3].norm(dim=-1)
            if use_step:
                length = (features[:, 1] + correction).clamp(-9, 6).exp()
        fixed = relative.clone()
        fixed[:, 1, :3, 3] = length[:, None] * direction
        return depth, fixed
    return correct


@torch.inference_mode()
def evaluate(args):
    report = load(args.readouts / 'comparison.json')
    weights_sha = digest(args.weights)
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    if f3:
        raise ValueError('The motion comparison requires the frozen no-F³ checkpoint')
    heads = {}
    for name in ('mvsec_cycle', 'mvsec_joint'):
        path = args.readouts / f'{name}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if digest(path) != report['checkpoints_sha256'][name] or state['geometry_sha256'] != weights_sha:
            raise ValueError(f'{name}: trained state or geometry hash differs from the report')
        head = ResidualDirection(state['model']['mean'].numel(), predict_step=name == 'mvsec_joint')
        head.load_state_dict(state['model'])
        heads[name] = head.cuda().eval()

    def motion_variants(voxel, elapsed):
        zero = torch.zeros_like(voxel)
        cycle = refine(heads['mvsec_cycle'], elapsed, use_step=False)
        direction = refine(heads['mvsec_joint'], elapsed, use_step=False)
        joint = refine(heads['mvsec_joint'], elapsed, use_step=True)
        return dict(matched=(voxel, None), zero=(zero, None), cycle=(voxel, cycle),
                    joint_direction=(voxel, direction), joint=(voxel, joint), joint_zero=(zero, joint))

    args.output.mkdir(parents=True)
    maps = calibration(args.calibration)
    perceptual = PerceptualMetrics('cuda')
    rows = []
    reference = {(row['flight'], row['start']): row for row in load(args.test)}
    for flight in ('indoor_flying1', 'indoor_flying2', 'indoor_flying3'):
        with h5py.File(args.root / f'{flight}_data.hdf5') as source:
            times = source['davis/left/image_raw_ts'][:]
        sequence = flight_windows(args.root, flight, 24, 4, None, *maps, raw_packets=True)
        for index, (start, _, (_, target), query, pose, packets) in enumerate(sequence):
            expected = reference[flight, start]
            if abs(float(pose[:3, 3].norm()) - expected['source_baseline_m']) > 1e-5:
                raise ValueError(f'Source poses changed for {flight}/{start}')
            voxel = torch.stack([voxelize(packet) for packet in packets])[None].cuda()
            field = voxel.new_zeros((1, 2, 32, 96, 128))
            k = query.new_tensor([[888.8889 * 224 / 640, 0, 111.5],
                                  [0, 888.8889 * 168 / 480, 83.5], [0, 0, 1]])
            intrinsics = k.expand(1, 2, 3, 3)
            elapsed = voxel.new_tensor([float(times[start + 4] - times[start])])
            scores = {}
            prefix = f'{flight}_{start}'
            save = index in (0, 11, 23)
            if save:
                write_gray_preview(args.output / f'{prefix}_target.png', target)
            for name, (events, adjust) in motion_variants(voxel, elapsed).items():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    scene = model(events, field, steps=steps, source_cameras=(intrinsics, None),
                                  metric_readout=adjust)
                file = args.output / f'{prefix}_{name}.png' if save else None
                score = image_scores(scene, query, target, perceptual, file)
                translation = scene['translation'][0].float()
                score['step_m'] = float(translation.norm())
                score['translation_error_m'] = float((translation - pose[:3, 3]).norm())
                scores[name] = score
            for name in ('matched', 'zero'):
                if abs(expected[name]['psnr'] - scores[name]['psnr']) > .002:
                    raise ValueError(f'Replayed rendering drifted for {flight}/{start}/{name}')
            rows.append(dict(flight=flight, start=start, sources=expected['sources'], target=expected['target'],
                             elapsed_seconds=float(elapsed[0]), arms=scores))
        print(flight, len(rows), flush=True)
    if len(rows) != 72 or {(row['flight'], row['start']) for row in rows} != reference.keys():
        raise ValueError('Scored windows differ from the locked 72-window MVSEC test')
    means = {name: {key: fmean(row['arms'][name][key] for row in rows)
                    for key in scores[name]} for name in scores}
    return dict(weights_sha256=weights_sha, test_sha256=digest(args.test), calibration_sha256=digest(args.calibration),
                checkpoints_sha256={key: report['checkpoints_sha256'][key] for key in heads},
                protocol='known source intrinsics; predicted source poses; direct grayscale at 128x96',
                windows=len(rows), means=means, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'calibration', 'assets', 'weights', 'readouts', 'test', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args)
    with (args.output / 'results.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
