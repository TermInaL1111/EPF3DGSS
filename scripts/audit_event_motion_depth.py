"""Test depth observability from within-packet event warping on fixed validation windows."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsec_data import resize_intrinsics
from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence
from eventscape_gaussian_data import EventScapeArchive, EventScapeGaussianSequence, NATIVE_K


MODEL_ARMS = ('original', 'shape', 'scale', 'scale_render')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def project(rays, offset, depth, k):
    points = rays * depth[:, None] + offset
    pixels = points @ k.T
    return pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-8), points[:, 2] > 0


def samples(depth, pixels):
    h, w = depth.shape
    xy = np.rint(pixels).clip(-1, max(h, w)).astype(np.int64)
    x, y = xy.T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return np.where(inside, depth[y.clip(0, h - 1), x.clip(0, w - 1)], 0)


def warp(depth, xy, rays, offset, k):
    # Solve approximately for the event ray's intersection with the endpoint depth map.
    z_ref = samples(depth, xy)
    supported = z_ref > 0
    for _ in range(3):
        z = (z_ref - offset[:, 2]) / rays[:, 2].clip(1e-8)
        projected, positive = project(rays, offset, z, k)
        z_ref = samples(depth, projected)
        supported &= (z > 0) & positive & (z_ref > 0)
    return projected, supported


def contrast(xy, positive, shape):
    h, w = shape
    x, y = xy.T
    xi, yi = x.astype(np.int64), y.astype(np.int64)
    dx, dy = x - xi, y - yi
    images = []
    for selected in (positive, ~positive):
        pixels = np.zeros(h * w, dtype=np.float64)
        for ox, wx in ((0, 1 - dx), (1, dx)):
            for oy, wy in ((0, 1 - dy), (1, dy)):
                address = ((yi + oy) * w + xi + ox)[selected]
                pixels += np.bincount(address, weights=(wx * wy)[selected], minlength=h * w)
        images.append(cv2.GaussianBlur(pixels.reshape(shape), (0, 0), sigmaX=1))
    return float(sum(np.square(image).sum() for image in images) / len(xy)**2)


def score_window(packet, time_start, time_end, endpoint, k, measured, predictions=None):
    x, y, t, p = packet
    keep = (t >= time_start) & (t < time_end)
    packet = packet[:, keep]
    if packet.shape[1] > 80000:
        packet = packet[:, np.linspace(0, packet.shape[1] - 1, 80000, dtype=np.int64)]
    x, y, t, p = packet
    fraction = (t - time_start) / (time_end - time_start)
    rotations = Slerp([0, 1], Rotation.from_matrix(np.stack((np.eye(3), endpoint[:3, :3]))))(fraction)
    rays = rotations.apply(np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T)
    endpoint_rotation = endpoint[:3, :3]
    rays = rays @ endpoint_rotation
    offset = (fraction[:, None] - 1) * (endpoint[:3, 3] @ endpoint_rotation)
    xy = np.column_stack((x, y))
    h, w = measured.shape
    valid_depth = measured > 0
    flat = np.where(valid_depth, np.median(measured[valid_depth]), 0)
    shuffled = measured.copy()
    shuffled[valid_depth] = np.random.default_rng(11).permutation(measured[valid_depth])
    candidates = {'identity': xy, 'rotation': project(rays, np.zeros_like(offset), np.ones(len(x)), k)[0]}
    support = np.ones(len(x), dtype=bool)
    depths = dict(measured=measured, constant=flat, shuffle=shuffled, half=measured * .5, double=measured * 2)
    depth_metrics = {}
    for name, depth in (predictions or {}).items():
        labelled = valid_depth & np.isfinite(depth) & (depth > 0)
        if labelled.sum() != valid_depth.sum():
            raise ValueError(f'{name}: predicted depth invalid on measured support')
        actual, estimate = measured[labelled], depth[labelled]
        scale = np.median(actual / estimate)
        depth_metrics[name] = dict(metric_absrel=float(np.mean(np.abs(estimate - actual) / actual)),
                                   aligned_absrel=float(np.mean(np.abs(estimate * scale - actual) / actual)),
                                   alignment_scale=float(scale), labelled_pixels=int(labelled.sum()))
        depths[name] = depth
        depths[f'{name}_aligned'] = depth * scale
    for name, depth in depths.items():
        candidates[name], available = warp(depth, xy, rays, offset, k)
        support &= available
    for projected in candidates.values():
        xx, yy = projected.T
        support &= (xx >= 1) & (yy >= 1) & (xx < w - 2) & (yy < h - 2)
    count = int(support.sum())
    if count < 256:
        return dict(events=len(x), shared_events=count, scores=None)
    scores = {name: contrast(projected[support], p[support] > 0, measured.shape)
              for name, projected in candidates.items()}
    return dict(events=len(x), shared_events=count, scores=scores,
                **({'depth': depth_metrics} if depth_metrics else {}),
                ratio_to_identity={name: value / scores['identity'] for name, value in scores.items()})


def audit(validation, dsec_cameras, esc_cameras, dsec, esc, limit, predict=None):
    dsec_manifest = json.loads(dsec_cameras.read_text())['sequences']
    esc_manifest = json.loads(esc_cameras.read_text())['sequences']
    axes = defaultdict(list)
    for row in json.loads(validation.read_text()):
        axes['eventscape' if row['sequence'].startswith('Town') else 'dsec'].append(row)
    records = []
    with ExitStack() as stack:
        archive = stack.enter_context(closing(EventScapeArchive(esc)))
        sources = {}
        for domain, rows in axes.items():
            if limit:
                rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(limit, len(rows)), dtype=int)]
            for row in rows:
                name, index = row['sequence'], row['frame']
                if domain == 'dsec':
                    if name not in sources:
                        sources[name] = stack.enter_context(closing(DSECTemporalGaussianSequence(
                            dsec, name, dsec_manifest[name]['cameras'], target_offset=4)))
                    source = sources[name]
                    earlier, later = (int(source.times[index + offset]) for offset in source.source_offsets)
                    packet = source.packet(1, index)
                    k = resize_intrinsics(source.event_k, (224, 168), (640, 480))
                    extrinsics = source.rgb_from_event
                    source_pose = source.camera(source.cameras[str(index)], source.source_offsets[1])
                    endpoint = np.linalg.solve(extrinsics, source_pose @ extrinsics)
                    measured = source.depth(index + source.source_offsets[1], event=True)
                    start, end = earlier - later, 0
                else:
                    if name not in sources:
                        sources[name] = EventScapeGaussianSequence(archive, name, esc_manifest[name], target_offset=4)
                    source = sources[name]
                    target = index + source.source_offsets[1]
                    start, end = (source.sequence.times[i] * 1e6 for i in (index, target))
                    packet = source.sequence.packet(target)
                    k = NATIVE_K
                    endpoint = source.camera(source.cameras[str(index)], source.source_offsets[1])
                    measured = source.sequence.depth(target)
                    measured = np.where(np.isfinite(measured) & (measured >= .1) & (measured <= 200), measured, 0)
                predictions = predict(source, index, measured.shape) if predict is not None else None
                report = score_window(packet, start, end, endpoint, k, measured, predictions)
                records.append(dict(domain=domain, sequence=name, frame=index, event_frame=index + 2,
                                    motion_m=float(np.linalg.norm(endpoint[:3, 3])), **report))
    return dict(scope='Fixed validation only; offline RGB-D PnP source-pair motion; last source packet',
                validation_sha256=digest(validation), dsec_cameras_sha256=digest(dsec_cameras),
                eventscape_cameras_sha256=digest(esc_cameras),
                summary=summarize_windows(records, predict is not None), windows=records)


def summarize_windows(records, with_predictions):
    groups = defaultdict(list)
    for row in records:
        groups[row['domain']].append(row)
    summary = {}
    for domain, rows in groups.items():
        accepted = [row for row in rows if row['scores'] is not None]
        rivals = ('identity', 'rotation', 'constant', 'shuffle', 'half', 'double')
        comparisons = {
            name: dict(measured_wins=sum(row['scores']['measured'] > row['scores'][name] for row in accepted),
                       mean_ratio=fmean(row['scores']['measured'] / row['scores'][name] for row in accepted))
            for name in rivals} if accepted else {}
        summary[domain] = dict(windows=len(rows), supported=len(accepted), comparisons=comparisons)
        if with_predictions and accepted:
            comparisons = {}
            for arm in MODEL_ARMS:
                measurements = {}
                for mode in ('real', 'zero'):
                    key, base = f'{arm}_{mode}', f'original_{mode}'
                    measurements[mode] = dict(
                        contrast_ratio=fmean(row['scores'][key] / row['scores'][base] for row in accepted),
                        aligned_contrast_ratio=fmean(row['scores'][key + '_aligned'] / row['scores'][base + '_aligned']
                                                    for row in accepted),
                        metric_absrel=fmean(row['depth'][key]['metric_absrel'] for row in accepted),
                        aligned_absrel=fmean(row['depth'][key]['aligned_absrel'] for row in accepted))
                    if arm != 'original':
                        for suffix, field in (('', 'metric_absrel'), ('_aligned', 'aligned_absrel')):
                            pairs = [(row['scores'][key + suffix] > row['scores'][base + suffix],
                                      row['depth'][key][field] < row['depth'][base][field]) for row in accepted]
                            measurements[mode][field + '_agreement'] = dict(
                                contrast_improved=sum(sharp for sharp, _ in pairs),
                                depth_improved=sum(depth for _, depth in pairs),
                                both_improved=sum(sharp and depth for sharp, depth in pairs))
                comparisons[arm] = measurements
            summary[domain]['predicted_depth'] = comparisons
    return summary


def frozen_predictor(assets, paths):
    import torch
    from event_dvlt import EventDVLT, load_scene_weights, voxelize

    model = EventDVLT(assets).cuda().eval()
    checkpoints = {arm: torch.load(path, map_location='cpu', weights_only=True) for arm, path in paths.items()}
    base = checkpoints['original']['model']
    weights_hashes = {arm: digest(path) for arm, path in paths.items()}
    for arm in MODEL_ARMS[1:]:
        checkpoint = checkpoints[arm]
        gauge = checkpoint['depth_gauge']
        expected = 'shape' if arm == 'shape' else 'scale'
        if (gauge['arm'] != expected or gauge['base_sha256'] != weights_hashes['original']
                or checkpoint['model'].keys() != base.keys()
                or any(not torch.equal(value, checkpoint['model'][name]) for name, value in base.items())):
            raise ValueError(f'{arm}: the frozen model or geometry arm changed')

    @torch.inference_mode()
    def predict(source, frame, shape):
        packets = [source.packet(index, frame) for index in range(2)]
        voxel = torch.stack([voxelize(packet) for packet in packets]).half()[None].cuda().float()
        feature = voxel.new_zeros((1, 2, 32, 96, 128))
        detail = voxel.new_zeros((1, 2, 32, 240, 320))
        intrinsics = source.event_k if isinstance(source, DSECTemporalGaussianSequence) else source.source_k
        k = torch.as_tensor(intrinsics, device=voxel.device, dtype=torch.float32)[None, None].expand(1, 2, 3, 3)
        predictions = {}
        for arm, checkpoint in checkpoints.items():
            steps, use_f3 = load_scene_weights(model, checkpoint)
            if use_f3 or steps != 16:
                raise ValueError(f'{arm}: checkpoint is not the expected event-only model')
            for mode, model_input in (('real', voxel), ('zero', torch.zeros_like(voxel))):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    cloud = model(model_input, feature, detail_field=detail, steps=steps, source_cameras=(k, None))
                depth = cloud['source_depth'][0, 1].float().cpu().numpy()
                if depth.shape != shape:
                    depth = cv2.resize(depth, shape[::-1], interpolation=cv2.INTER_LINEAR)
                predictions[f'{arm}_{mode}'] = depth
        return predictions

    return predict, weights_hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('validation', 'dsec_cameras', 'eventscape_cameras', 'dsec', 'eventscape_zip', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--assets', type=Path)
    for arm in MODEL_ARMS:
        parser.add_argument(f'--{arm.replace("_", "-")}', type=Path)
    args = parser.parse_args()
    paths = {arm: getattr(args, arm) for arm in MODEL_ARMS}
    predict = None
    if any(paths.values()) or args.assets:
        if not all(paths.values()) or args.assets is None:
            parser.error('Prediction mode requires assets and all four matched checkpoints')
        predict, weights_hashes = frozen_predictor(args.assets, paths)
    report = audit(args.validation, args.dsec_cameras, args.eventscape_cameras, args.dsec, args.eventscape_zip,
                   args.limit, predict)
    if predict is not None:
        report['weights_sha256'] = weights_hashes
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as stream:
        stream.write(payload)
