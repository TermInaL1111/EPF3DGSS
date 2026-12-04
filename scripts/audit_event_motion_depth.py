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


def score_window(packet, time_start, time_end, endpoint, k, measured):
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
    for name, depth in (('measured', measured), ('constant', flat), ('shuffle', shuffled),
                        ('half', measured * .5), ('double', measured * 2)):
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
                ratio_to_identity={name: value / scores['identity'] for name, value in scores.items()})


def audit(validation, dsec_cameras, esc_cameras, dsec, esc, limit):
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
                report = score_window(packet, start, end, endpoint, k, measured)
                records.append(dict(domain=domain, sequence=name, frame=index, event_frame=index + 2,
                                    motion_m=float(np.linalg.norm(endpoint[:3, 3])), **report))
    summary = {}
    for domain in axes:
        rows = [row for row in records if row['domain'] == domain]
        accepted = [row for row in rows if row['scores'] is not None]
        rivals = ('identity', 'rotation', 'constant', 'shuffle', 'half', 'double')
        comparisons = {
            name: dict(measured_wins=sum(row['scores']['measured'] > row['scores'][name] for row in accepted),
                       mean_ratio=fmean(row['scores']['measured'] / row['scores'][name] for row in accepted))
            for name in rivals} if accepted else {}
        summary[domain] = dict(windows=len(rows), supported=len(accepted), comparisons=comparisons)
    return dict(scope='Fixed validation only; offline RGB-D PnP source-pair motion; last source packet',
                validation_sha256=digest(validation), dsec_cameras_sha256=digest(dsec_cameras),
                eventscape_cameras_sha256=digest(esc_cameras), summary=summary, windows=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('validation', 'dsec_cameras', 'eventscape_cameras', 'dsec', 'eventscape_zip', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    report = audit(args.validation, args.dsec_cameras, args.eventscape_cameras, args.dsec, args.eventscape_zip, args.limit)
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as stream:
        stream.write(payload)
