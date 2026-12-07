"""Verify local Replica event files, reference trajectories and adaptation splits."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def inventory(root, archive):
    split = json.loads((archive / 'adaptation_split_1204.json').read_text())
    roles = {scene: role for role in ('train', 'validation', 'test') for scene in split[role]}
    assert len(roles) == 5 and {path.name for path in root.iterdir() if path.is_dir()} == roles.keys()
    result = {}
    for name, role in sorted(roles.items()):
        scene = root / name
        times = np.loadtxt(scene / 'poses_ts.txt')
        poses = np.loadtxt(scene / 'traj.txt').reshape(-1, 4, 4)
        images = sorted((scene / 'images').glob('*.jpg'))
        stream = scene / 'event_threshold_0.1/gray_events_data.npy'
        events = np.load(stream, mmap_mode='r', allow_pickle=False)
        assert events.dtype == np.float64 and events.ndim == 2 and events.shape[1] == 4
        assert stream.stat().st_size == events.offset + events.nbytes
        assert len(images) == len(times) == len(poses) and np.all(np.diff(times) > 0)
        assert np.isfinite(poses).all()
        event_begin, event_end = float(events[0, 2]), float(events[-1, 2])
        assert event_begin <= times[0] < times[-1] <= event_end
        report = json.loads((archive / name / 'results.json').read_text())
        assert report['scene'] == name and report['weights_sha256'] == split['source_checkpoint_sha256']
        assert digest(scene / 'poses_ts.txt') == report['timestamp_sha256']
        assert digest(scene / 'traj.txt') == report['reference_pose_sha256']
        query_frames = {row['target_frame'] for row in report['rows']}
        assert len(query_frames) == 49 and min(query_frames) >= 0 and max(query_frames) < len(times)
        complete_windows = sum(times[i - 1] - .05 >= event_begin and times[i + 1] <= event_end
                               for i in range(3, len(times) - 1, 2))
        result[name] = dict(role=role, frames=len(times), benchmark_queries=len(query_frames),
                            events=len(events), event_file_bytes=stream.stat().st_size,
                            event_time_range_s=[event_begin, event_end],
                            pose_time_range_s=[float(times[0]), float(times[-1])],
                            archived_event_sha256=report['events_sha256'],
                            reference_pose_sha256=report['reference_pose_sha256'],
                            timestamp_sha256=report['timestamp_sha256'],
                            complete_temporal_windows=int(complete_windows))
    return dict(scenes=result, total_events=sum(row['events'] for row in result.values()),
                train_windows=sum(row['complete_temporal_windows'] for row in result.values()
                                  if row['role'] == 'train'),
                notes='Event lengths and endpoint timestamps verified by memory mapping. Event SHA-256 values are the historical full-file hashes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.dataset, args.archive), indent=2, allow_nan=False))
