"""Lock independent longer fitting prefixes using only camera and event checks."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from dsec_data import DSECSequence
from eventscape_data import EventScapeArchive, EventScapeSequence
from eventscape_gaussian_data import reference_camera
from prepare_dsec_lidar_reference import align_windows, pose_trajectory


FIT = 28
QUERIES = 4
COUNT = FIT + QUERIES
DSEC_SEQUENCE = 'zurich_city_01_c'


def dsec_reference(root, lidar):
    name = DSEC_SEQUENCE
    drive = lidar / name.rsplit('_', 1)[0]
    times, poses, _, _ = pose_trajectory(drive / 'lidar_imu.bag')
    with closing(DSECSequence(root, name, monocular=True, require_disparity=False)) as scene:
        candidates = []
        for start in range(2, len(scene.times) - 2*(COUNT - 1), 2):
            frames = list(range(start, start+2*COUNT, 2))
            if np.max(np.diff(scene.times[start:frames[-1]+1])) > 150000:
                continue
            if any(not (scene.root / f'images/left/rectified/{frame:06}.png').is_file() for frame in frames):
                continue
            candidates.append(frames)
        aligned = align_windows(root, name, candidates, drive, times, poses)
    if not aligned:
        raise ValueError('No synchronized DSEC training prefix and queries')
    start = min(aligned, key=int)
    return dict(reference='KISS-ICP pseudo ground truth from official Velodyne scans',
                sequences={name: {start: aligned[start]}}, eligible_starts=len(aligned),
                selection='earliest synchronized even-start clip at stride two')


def eventscape_reference(archive, inc_configs):
    y, x = np.indices((256, 512))
    tiles = ((y//32 + x//32) % 2).astype(bool)
    attempted = []
    config = yaml.safe_load((inc_configs / 'replica_room0.yaml').read_text())
    fallback = yaml.safe_load((inc_configs / 'simu_event.yaml').read_text())
    init_frames = config['initialization']['num_frames_for_init']
    minimum = fallback['initialization']['max_n_winsize'] + 10
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    with closing(EventScapeArchive(archive)) as data:
        names = sorted((name for name in data.sequences if int(name.split('_')[-1]) > 105),
                       key=lambda name: int(name.split('_')[-1]))
        for name in names:
            source = EventScapeSequence(data, name)
            if len(source.ends) < COUNT:
                attempted.append(dict(sequence=name, reason='insufficient_frames'))
                continue
            initial_events = sum(source.packet(index).shape[1] for index in range(1, init_frames + 1))
            if initial_events <= minimum:
                attempted.append(dict(sequence=name, reason='initialization_events', count=initial_events))
                continue
            cameras = []
            first = cv2.cvtColor(source.rgb(0), cv2.COLOR_RGB2GRAY)
            depth = source.depth(0)
            for index in range(1, COUNT):
                target = cv2.cvtColor(source.rgb(index), cv2.COLOR_RGB2GRAY)
                pose = reference_camera(first, target, depth, tiles)
                if pose is None:
                    attempted.append(dict(sequence=name, reason='first_frame_pnp', frame=index))
                    break
                cameras.append(pose)
            if len(cameras) == COUNT - 1:
                return dict(reference='first-frame RGB-D PnP, independently checked spatial tiles',
                            sequences={name: {'0': cameras}}, initial_events=initial_events,
                            initialization_event_check=dict(intervals=init_frames, minimum_exclusive=minimum),
                            skipped=attempted,
                            selection='earliest numerically indexed unused sequence from 106, start zero')
    raise ValueError(f'No EventScape sequence passed preflight: {attempted}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('dsec', 'lidar', 'eventscape', 'inc_configs', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset, report in (('dsec', dsec_reference(args.dsec, args.lidar)),
                            ('eventscape', eventscape_reference(args.eventscape, args.inc_configs))):
        print(dataset, list(report['sequences']), flush=True)
        destination = args.output / f'{dataset}_reference.json'
        payload = json.dumps(dict(fitted_frames=FIT, query_frames=QUERIES, **report), indent=2, allow_nan=False) + '\n'
        if destination.exists() and destination.read_text() != payload:
            raise ValueError(f'Existing reference differs at {destination}')
        destination.write_text(payload)
