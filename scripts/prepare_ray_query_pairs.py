"""Pair lower- and higher-parallax training queries on the same event sources."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dsec_span_gaussian_data import load_span_training
from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence, load_dsec_camera_splits


def project_support(depth, rays, source, query, intrinsic):
    valid = (depth > 0) & np.isfinite(depth)
    points = (rays[valid] * depth[valid, None]) @ source[:3, :3].T + source[:3, 3]
    if len(points) < 16:
        return 0., 0.
    local = (points - query[:3, 3]) @ query[:3, :3]
    homogeneous = local @ intrinsic.T
    pixels = homogeneous[:, :2] / np.maximum(local[:, 2:3], 1e-6)
    inside = ((local[:, 2] > 0) & (pixels >= 0).all(1) & (pixels < [640, 480]).all(1))
    if inside.sum() < 16:
        return 0., 0.
    first = points[inside] - source[:3, 3]
    second = local[inside] @ query[:3, :3].T
    cosine = (first * second).sum(1) / (np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)).clip(1e-6)
    parallax = np.degrees(np.arccos(cosine.clip(-1, 1)))
    return float(inside.mean()), float(np.median(parallax))


def prepare(root, manifest, cameras):
    training = load_dsec_camera_splits(cameras)['train']
    sequences, variants, offsets = load_span_training(manifest, cameras, training)
    report = json.loads(manifest.read_bytes())
    spans = sorted({span for span, _ in variants})
    for name, cohort in sequences.items():
        pairs = {}
        with closing(DSECTemporalGaussianSequence(root, name)) as scene:
            rays = scene.event_label_rays[8::16, 8::16]
            for i, (frame, anchor) in enumerate(sorted(cohort['anchors'].items(), key=lambda row: int(row[0]))):
                span = spans[i % len(spans)]
                events = np.asarray(anchor['event_c2w'])
                rgb = np.linalg.inv(scene.rgb_from_event) @ np.asarray(anchor['rgb_c2w'])
                sources = (0, offsets.index(span))
                depths = [scene.depth(int(frame) + offsets[j], event=True)[8::16, 8::16] for j in sources]
                candidates = []
                # Compare only interpolation targets so parallax does not also change query regime.
                for offset in (offset for offset in offsets if 3 <= offset <= span - 3):
                    supports = [project_support(depth, rays, events[j], rgb[offsets.index(offset)], scene.rgb_k)
                                for depth, j in zip(depths, sources, strict=True)]
                    usable = [angle for support, angle in supports if support >= .30]
                    if usable:
                        candidates.append((min(usable), offset, supports))
                if len(candidates) < 2:
                    continue
                near, far = min(candidates), max(candidates)
                pairs[frame] = dict(anchor, query_pair=dict(source=span, near=near[1], far=far[1],
                                                           near_degrees=near[0], far_degrees=far[0],
                                                           near_support=near[2], far_support=far[2]))
        print(name, len(pairs), '/', len(cohort['anchors']), flush=True)
        report['sequences'][name]['anchors'] = pairs
    report['sequences'] = {k: v for k, v in report['sequences'].items() if v['anchors']}
    if not report['sequences']:
        raise ValueError('No training anchors have matched query pairs')
    report['parent_manifest_sha256'] = sha256(manifest.read_bytes()).hexdigest()
    report['query_policy'] = ('interpolation-only; minimum/maximum median ray angle over supported sources, '
                              '>=30% projected frustum support')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'manifest', 'cameras', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = prepare(args.root, args.manifest, args.cameras)
    with args.out.open('x') as stream:
        json.dump(report, stream, separators=(',', ':'), allow_nan=False)
