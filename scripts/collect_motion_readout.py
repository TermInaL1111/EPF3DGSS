"""Cache frozen forward and reverse two-view geometry for motion adaptation."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from dsec_data import DSECSequence
from dsec_metric_readout import metric_features
from dvlt.common.rays import rays_to_pose
from evaluate_replica_epf import cohort, load_voxels
from event_dvlt import EventDVLT, load_scene_weights, voxelize
from eventscape_data import EventScapeArchive, EventScapeSequence


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def spaced(rows, count):
    count = max(0, min(count, len(rows)))
    return [rows[i] for i in np.linspace(0, len(rows) - 1, count, dtype=int)]


def dsec_pairs(args):
    groups = defaultdict(list)
    for row in load(args.dsec_pairs)['pairs']:
        groups[row['sequence']].append(row)
    train = {name: [(row['frames'], row['event_c2w'][1]) for row in spaced(rows, 24)]
             for name, rows in groups.items()}
    test = {}
    for name, row in load(args.wide_dsec)['sequences'].items():
        if row['used_as_validation']:
            continue
        test[name] = [([window['frames'][0], window['frames'][50]], window['event_c2w'][50])
                      for window in row['windows']]
    if train.keys() & test.keys():
        raise ValueError('DSEC split overlap')
    for split, cases in (('train', train), ('test', test)):
        for name, rows in cases.items():
            with closing(DSECSequence(args.dsec, name, window_us=50000, monocular=True)) as data:
                for frames, pose in rows:
                    elapsed = float(np.diff(data.times[frames])[0]) * 1e-6
                    samples = [voxelize(data.packet(0, i)) for i in frames]
                    yield 'dsec', split, name, frames, pose, elapsed, samples


def eventscape_pairs(args):
    for split, name, cap in (('train', 'Town01-03_train.zip', 128), ('val', 'Town05_val.zip', 64)):
        manifest = load(args.eventscape_cameras / f'{split}.json')['sequences']
        windows = [(scene, int(i), views[1]['c2w'])
                   for scene, rows in sorted(manifest.items()) for i, views in sorted(rows.items(), key=lambda x: int(x[0]))]
        # Retain the scarce non-forward examples and >5-degree yaw cases in training.
        informative = []
        if split == 'train':
            for i, (_, _, pose) in enumerate(windows):
                t = np.asarray(pose)[:3, 3]
                yaw = float(np.degrees(np.arctan2(pose[0][2], pose[2][2])))
                if t[2] < 0 or np.linalg.norm(t[:2]) > abs(t[2]) or abs(yaw) >= 5:
                    informative.append(i)
        kept = set(spaced(informative, cap))
        selected = sorted(kept.union(spaced([i for i in range(len(windows)) if i not in kept], cap - len(kept))))
        with closing(EventScapeArchive(args.eventscape / name)) as archive:
            scene = None
            for index in selected:
                current, frame, pose = windows[index]
                if current != scene:
                    data = EventScapeSequence(archive, current)
                    scene = current
                indices = [frame, frame + 4]
                elapsed = float(np.diff(data.times[indices])[0])
                samples = []
                for i in indices:
                    packet = data.packet(i).astype(np.float64)
                    packet[:2] *= np.array([640/512, 480/256])[:, None]
                    samples.append(voxelize(packet))
                yield 'eventscape', split, current, indices, pose, elapsed, samples


def replica_pairs(args):
    for path in sorted(args.replica_reference.glob('*/results.json')):
        scene = path.parent.name
        directory = args.replica / scene
        saved = load(path)['trajectory']
        config = yaml.safe_load((args.replica_configs / f'replica_{scene}.yaml').read_text())
        times = np.loadtxt(directory / 'poses_ts.txt')
        fit, _, _ = cohort(config, len(times))
        if fit[1:].tolist() != saved['frames'] or not np.array_equal(times[fit[1:]], saved['timestamps_seconds']):
            raise ValueError(f'Replica reference timestamps differ for {scene}')
        c2w = np.asarray(saved['reference_c2w'])
        raster = config['cam']
        raw = np.load(directory / 'event_threshold_0.1/gray_events_data.npy', mmap_mode='r')
        voxels = load_voxels(raw, times, fit, (raster['W'], raster['H']))
        for i, j, pose in zip(fit[1:-1], fit[2:], np.linalg.solve(c2w[:-1], c2w[1:]), strict=True):
            yield 'replica', 'test', scene, [int(i), int(j)], pose, times[j] - times[i], [voxels[i], voxels[j]]


@torch.inference_mode()
def features(model, steps, samples, elapsed):
    pair = torch.stack(samples).cuda()
    voxel = torch.stack((pair, pair.flip([0])))
    field = voxel.new_zeros((2, 2, 32, 96, 128))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tokens, pos, _ = model.geometry(voxel, field, steps=steps)
        raw = model.backbone._decode(tokens, 168, 224, 2, 2, pos)
    rays = raw['rays'].float()
    fitted, _ = rays_to_pose(rays, torch.ones_like(rays[..., 0]), 168, 224, 14)
    relative = torch.linalg.solve(fitted[:, :1], fitted)
    scale = model.log_metric_scale.exp()
    relative[..., :3, 3] *= scale
    depth = F.interpolate(raw['depth'].reshape(4, 1, 168, 224).float(), (480, 640),
                          mode='bilinear', align_corners=False).reshape(2, 2, 480, 640) * scale
    confidence = raw['depth_conf'].reshape(2, 2, 168, 224).float()
    values = metric_features(voxel, depth, confidence, relative, voxel.new_full((2,), elapsed))
    if not values.isfinite().all():
        raise ValueError('Nonfinite frozen motion features')
    return values.tolist()


def collect(args):
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    if f3:
        raise ValueError('Motion readout requires the existing no-F³ geometry')
    rows = []
    for groups in (dsec_pairs, eventscape_pairs, replica_pairs):
        start = len(rows)
        for domain, split, scene, indices, pose, elapsed, samples in groups(args):
            rotation = np.asarray(pose)
            rows.append(dict(domain=domain, split=split, sequence=scene, frames=indices,
                             elapsed_s=elapsed, reference_c2w=rotation.tolist(),
                             features=features(model, steps, samples, elapsed)))
            if len(rows) % 50 == 0:
                print(len(rows), domain, split, scene, flush=True)
        print(groups.__name__, len(rows) - start, flush=True)
    return dict(weights_sha256=digest(args.weights), steps=steps, dsec_train_sha256=digest(args.dsec_pairs),
                dsec_wide_sha256=digest(args.wide_dsec),
                eventscape_sha256={role: digest(args.eventscape_cameras / f'{role}.json') for role in ('train', 'val')},
                replica_sha256={p.parent.name: digest(p) for p in args.replica_reference.glob('*/results.json')},
                rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'weights', 'dsec', 'dsec_pairs', 'wide_dsec', 'eventscape', 'eventscape_cameras',
                 'replica', 'replica_configs', 'replica_reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = collect(args)
    with args.output.open('x') as stream:
        json.dump(report, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
