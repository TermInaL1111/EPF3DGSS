"""Prepare a DSEC benchmark with two source timestamps 50 image frames apart."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from dsec_data import DSECSequence
from prepare_dsec_lidar_reference import align_windows, pose_trajectory

SOURCE_OFFSETS = (0, 50)
TARGET_OFFSETS = (10, 25, 40, 60)


def prepare(root, odometry, config, count):
    source = json.loads(config.read_text())
    training = set(source['train'])
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in training)
    trajectories = {}
    sequences = {}
    for name in names:
        drive_name = name.rsplit('_', 1)[0]
        drive = odometry / drive_name
        if not (drive / 'lidar_imu.bag').is_file():
            raise FileNotFoundError(drive / 'lidar_imu.bag')
        if drive_name not in trajectories:
            times, poses, _, _ = pose_trajectory(drive / 'lidar_imu.bag')
            trajectories[drive_name] = (times, poses)
            print(drive_name, len(times), 'LiDAR scans registered', flush=True)
        with closing(DSECSequence(root, name, window_us=50000, monocular=True)) as sequence:
            eligible = set(sequence.indices)
            candidates = []
            for start in sorted(eligible):
                end = start + TARGET_OFFSETS[-1]
                if start + SOURCE_OFFSETS[1] not in eligible or end >= len(sequence.times):
                    continue
                if np.max(np.diff(sequence.times[start:end + 1])) > 150000:
                    continue
                if any(not (sequence.root / f'images/left/rectified/{start + offset:06}.png').is_file()
                       for offset in (*SOURCE_OFFSETS, *TARGET_OFFSETS)):
                    continue
                candidates.append(list(range(start, end + 1)))
            aligned = align_windows(root, name, candidates, drive, *trajectories[drive_name])
            # Pick nonoverlapping spans before running a reconstruction model.
            nonoverlapping = []
            for start, row in sorted(aligned.items(), key=lambda item: int(item[0])):
                if not nonoverlapping or row['frames'][0] > nonoverlapping[-1]['frames'][-1]:
                    nonoverlapping.append(row)
            if not nonoverlapping:
                raise ValueError(f'No synchronized 50-frame span in {name}')
            take = np.linspace(0, len(nonoverlapping) - 1, min(count, len(nonoverlapping)), dtype=int)
            windows = [nonoverlapping[position] for position in take]
            for row in windows:
                row['source_displacement_m'] = float(np.linalg.norm(
                    np.asarray(row['event_c2w'])[SOURCE_OFFSETS[1], :3, 3]))
            sequences[name] = dict(
                used_as_validation=name in source['val'], candidates=len(candidates),
                synchronized=len(aligned), nonoverlapping=len(nonoverlapping), windows=windows)
            print(name, len(windows), 'nonoverlapping spans selected', flush=True)
    return dict(reference='DSEC Velodyne KISS-ICP, rectified event and RGB cameras',
                source_offsets=SOURCE_OFFSETS, target_offsets=TARGET_OFFSETS,
                event_window_us=50000, sequences=sequences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'odometry', 'training_config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--per-sequence', type=int, default=3)
    args = parser.parse_args()
    if args.per_sequence < 1:
        parser.error('--per-sequence must be positive')
    report = prepare(args.root, args.odometry, args.training_config, args.per_sequence)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(args.out)
