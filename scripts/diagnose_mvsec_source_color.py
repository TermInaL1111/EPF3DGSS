"""Separate the MVSEC appearance and geometry effects using source APS controls."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from evaluate_inceventgs_pair import aligned_scores
from event_dvlt import EventDVLT, load_scene_weights, render, voxelize
from image_metrics import PerceptualMetrics, gray_metrics
from mvsec_transfer import MVSEC_RASTER_K, calibration, flight_windows, write_gray_preview
from scripts.collect_motion_readout import digest, load
from train_dsec_gaussians import source_color_control


def predicted_cameras(cloud):
    pose = torch.eye(4, device=cloud['centers'].device).repeat(2, 1, 1)
    pose[1, :3, :3] = cloud['rotation'][0]
    pose[1, :3, 3] = cloud['translation'][0]
    return pose


def aggregate(rows):
    arms = rows[0]['arms']
    return {arm: {mode: {key: fmean(row['arms'][arm][mode][key] for row in rows)
                         for key in arms[arm][mode]}
                  for mode in arms[arm]} for arm in arms}


@torch.inference_mode()
def evaluate(args):
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    if f3:
        raise ValueError('The appearance diagnostic requires the frozen no-F³ model')
    expected = {(row['flight'], row['start']): row for row in load(args.test)}
    maps = calibration(args.calibration)
    perceptual = PerceptualMetrics('cuda')
    args.output.mkdir(parents=True)
    rows, corrections = [], {}
    for flight in ('indoor_flying1', 'indoor_flying2', 'indoor_flying3'):
        captured = []
        with h5py.File(args.root / f'{flight}_data.hdf5') as aps:
            cameras = aps['davis/left/image_raw']
            for start, _, (_, target), query, late_pose, packets in flight_windows(
                    args.root, flight, 24, 4, None, *maps, raw_packets=True):
                truth = expected[flight, start]
                frames = [start, start + 4]
                if truth['sources'] != frames or truth['target'] != start + 2:
                    raise ValueError('Sources or target differ from the locked 72-window evaluation')
                source_gray = np.stack([cv2.remap(cameras[i], *maps[1], cv2.INTER_LINEAR) for i in frames])
                gray = torch.as_tensor(source_gray, device=query.device).float() / 255
                k = query.new_tensor([[888.8889 * 224 / 640, 0, 111.5],
                                      [0, 888.8889 * 168 / 480, 83.5], [0, 0, 1]])
                query_k = query.new_tensor(MVSEC_RASTER_K)
                voxels = torch.stack([voxelize(packet) for packet in packets])[None].cuda()
                field = voxels.new_zeros((1, 2, 32, 96, 128))
                reference = torch.stack((torch.eye(4, device=query.device), late_pose))
                results = {}
                for arm, volume in (('matched', voxels), ('zero', torch.zeros_like(voxels))):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        cloud = model(volume, field, steps=steps, source_cameras=(k.expand(1, 2, 3, 3), None))
                    cases = {
                        arm: cloud,
                        f'{arm}_aps': source_color_control(cloud, predicted_cameras(cloud), query_k, gray),
                        f'{arm}_aps_reference_projection': source_color_control(cloud, reference, query_k, gray),
                    }
                    for name, candidate in cases.items():
                        results[name] = F.avg_pool2d(render(candidate, query[None], query_k[None]), 5)[0]
                captured.append((truth, target, results))
        targets = torch.stack([target for _, target, _ in captured])
        target_bytes = (targets * 255).round().byte()
        per_arm = {}
        corrections[flight] = {}
        for arm in captured[0][2]:
            images = torch.stack([prediction[arm] for _, _, prediction in captured])
            psnr, ssim = gray_metrics(images, targets)
            calibrated, transform, _ = aligned_scores(images, target_bytes, perceptual)
            corrections[flight][arm] = transform
            per_arm[arm] = [
                dict(direct=dict(psnr=float(psnr[i]), ssim=float(ssim[i]),
                                 **perceptual(images[i:i+1], targets[i:i+1])),
                     log_affine=calibrated[i])
                for i in range(len(images))]
        for i, (truth, target, predictions) in enumerate(captured):
            metrics = {arm: scores[i] for arm, scores in per_arm.items()}
            for original in ('matched', 'zero'):
                if abs(truth[original]['psnr'] - metrics[original]['direct']['psnr']) > .002:
                    raise ValueError(f'{flight}/{truth["start"]}: direct PSNR replay mismatch')
            if i in (0, 11, 23):
                prefix = f'{flight}_{truth["start"]}'
                write_gray_preview(args.output / f'{prefix}_target.png', target)
                for name, image in predictions.items():
                    write_gray_preview(args.output / f'{prefix}_{name}.png', image)
            rows.append({**{key: truth[key] for key in ('flight', 'start', 'sources', 'target')},
                         'arms': metrics})
        print(flight, len(rows), flush=True)
    if len(rows) != 72 or {(r['flight'], r['start']) for r in rows} != expected.keys():
        raise ValueError('The appearance diagnostic did not score the full locked test cohort')
    return dict(test_sha256=digest(args.test), weights_sha256=digest(args.weights),
                calibration_sha256=digest(args.calibration),
                means=aggregate(rows), scene_brightness_fit=corrections, windows=len(rows), rows=rows,
                protocol='diagnostic source APS only; fixed centers, scales and opacity; known query')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'calibration', 'assets', 'weights', 'test', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = evaluate(args)
    with (args.output / 'results.json').open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')
