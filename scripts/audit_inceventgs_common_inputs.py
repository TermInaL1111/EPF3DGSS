"""Verify each archived IncEventGS/EPF pair uses the locked event prefix and query cameras."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_inceventgs_pair import hash_file, query_in_method_frame, reference_targets


def register_targets(cohort, runs, dsec, eventscape):
    scenes = {}
    for expected in json.loads(cohort.read_text())['cohorts']:
        clip = expected['clip']
        cut = len(expected['fitted_frames'])
        source = runs / clip
        meta = json.loads((source / 'export.json').read_text())
        trajectory = source / 'traj.txt'
        timestamp_path = source / 'poses_ts.txt'
        reference = Path(meta['reference_source'])
        if (meta['dataset'] != expected['dataset'] or meta['sequence'] != expected['sequence']
                or meta['frame_ids'] != expected['fitted_frames'] + expected['target_frames']
                or hash_file(reference) != expected['reference_sha256']):
            raise ValueError(f'{clip}: the reference or registered frame identities changed')
        root = dsec if expected['dataset'] == 'dsec' else eventscape
        poses = np.loadtxt(trajectory).reshape(-1, 4, 4)
        timestamps = np.loadtxt(timestamp_path)
        target, queries, intrinsics = reference_targets(meta, poses, cut, root)
        if (target.shape[0] != len(expected['target_frames']) or not np.isfinite(queries).all()
                or not np.isfinite(intrinsics).all() or np.any(np.diff(timestamps) <= 0)):
            raise ValueError(f'{clip}: invalid query cameras, times or target images')
        scenes[clip] = dict(target_frames=expected['target_frames'], target_times_s=timestamps[cut:].tolist(),
                            grayscale_shape=target.shape,
                            target_gray_sha256=[sha256(image.tobytes()).hexdigest() for image in target],
                            query_intrinsics=intrinsics.tolist(), query_c2w=queries.tolist(),
                            reference_sha256=expected['reference_sha256'], trajectory_sha256=hash_file(trajectory),
                            timestamps_sha256=hash_file(timestamp_path))
    return dict(cohort_sha256=hash_file(cohort), scenes=scenes)


def audit(cohort, runs, dsec, eventscape):
    result = {}
    for expected in json.loads(cohort.read_text())['cohorts']:
        clip = expected['clip']
        cut = len(expected['fitted_frames'])
        source, run = runs / clip, runs / f'{clip}_holdout{cut}'
        meta = json.loads((source / 'export.json').read_text())
        report = json.loads((run / 'paired.json').read_text())
        timing = run / 'event_only/scene.pt'
        stream = run / 'fit_input/event_threshold_0.1/gray_events_data.npy'
        events = np.load(stream, mmap_mode='r', allow_pickle=False)
        timestamps = np.loadtxt(source / 'poses_ts.txt')
        bounds = np.searchsorted(events[:, 2].astype(np.float32), timestamps[:cut].astype(np.float32))
        counts = np.diff(bounds)
        checkpoint = torch.load(timing, map_location='cpu', weights_only=True)
        if (len(counts) != cut - 1 or np.any(counts <= 0) or bounds[0] != 0 or bounds[-1] != len(events)
                or len(events) != expected['event_count'] or events[-1, 2] >= timestamps[cut - 1]
                or hash_file(stream) != expected['event_sha256']
                or checkpoint['frames'] != list(range(1, cut))
                or not np.allclose(checkpoint['timestamps'], timestamps[1:cut], atol=.0002, rtol=0)
                or hash_file(timing) != report['inc_checkpoint_sha256']):
            raise ValueError(f'{clip}: common event prefix or fitted times changed')
        poses = np.loadtxt(source / 'traj.txt').reshape(-1, 4, 4)
        root = dsec if expected['dataset'] == 'dsec' else eventscape
        target, queries, intrinsics = reference_targets(meta, poses, cut, root)
        rows = report['results']
        if (meta['frame_ids'][:cut] != expected['fitted_frames']
                or meta['frame_ids'][cut:] != expected['target_frames']
                or [row['frame_id'] for row in rows] != expected['target_frames']
                or not np.array_equal(intrinsics, report['query_intrinsics'])
                or not np.array_equal(timestamps[cut:], [row['relative_time_seconds'] for row in rows])
                or not np.array_equal(queries, [row['query_c2w'] for row in rows])):
            raise ValueError(f'{clip}: held-out cameras or frames changed')
        payload = run / 'paired.npz'
        with np.load(payload, allow_pickle=False) as stored:
            if hash_file(payload) != report['float_renders']['sha256'] or not np.array_equal(stored['target'], target):
                raise ValueError(f'{clip}: target pixels or float render payload changed')
        methods = {}
        for method in ('epf', 'inceventgs'):
            metrics = report['metrics'][method]
            transformed = query_in_method_frame(queries, np.asarray(metrics['source_rotation']),
                                                np.asarray(metrics['source_translation']), metrics['source_scale'])
            if not np.array_equal(transformed, [row['scores'][method]['query_in_model_frame'] for row in rows]):
                raise ValueError(f'{clip}: query transform changed for {method}')
            if method == 'inceventgs' and metrics['seconds'] != checkpoint['optimization_seconds']:
                raise ValueError(f'{clip}: optimization timer disagrees with the checkpoint')
            methods[method] = {key: metrics[key] for key in ('seconds', 'metrics')}
        result[clip] = dict(event_count=len(events), event_sha256=expected['event_sha256'],
                            event_counts_per_interval=counts.tolist(), fitted_frames=expected['fitted_frames'],
                            fitted_times_s=timestamps[:cut].tolist(), query_frames=expected['target_frames'],
                            query_times_s=timestamps[cut:].tolist(), query_intrinsics=intrinsics.tolist(),
                            query_c2w=queries.tolist(), grayscale_sha256=sha256(target.tobytes()).hexdigest(),
                            methods=methods)
    return dict(cohort_sha256=hash_file(cohort), scenes=result,
                timing=dict(epf='synchronized forward after voxelization and GPU transfer',
                            inceventgs='synchronized tracking and mapping loop before checkpoint export',
                            both='exclude held-out query rendering and metrics'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cohort', 'runs', 'dsec', 'eventscape', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--register-queries', action='store_true')
    parser.add_argument('--verify-queries', action='store_true')
    args = parser.parse_args()
    if args.register_queries or args.verify_queries:
        registration = register_targets(args.cohort, args.runs, args.dsec, args.eventscape)
        payload = json.dumps(registration, indent=2, allow_nan=False) + '\n'
        if args.out.exists() or args.verify_queries:
            if args.out.read_text() != payload:
                raise ValueError('Registered query targets or camera matrices changed')
        else:
            with args.out.open('x') as stream:
                stream.write(payload)
        raise SystemExit(0)
    result = audit(args.cohort, args.runs, args.dsec, args.eventscape)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
