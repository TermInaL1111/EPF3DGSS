"""Cache MVSEC sideward and backward motion, with whole flights held out."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import torch

from event_dvlt import EventDVLT, load_scene_weights, voxelize
from mvsec_gaussian_data import MVSECTemporalGaussianSequence
from scripts.collect_motion_readout import digest, features, load, spaced


def motion_class(translation):
    if np.linalg.norm(translation) < .01:
        return 'stationary'
    if np.linalg.norm(translation[:2]) > abs(translation[2]):
        return 'lateral'
    return 'backward' if translation[2] < 0 else 'forward'


def training_cases(source):
    groups = defaultdict(list)
    for frame in source.indices:
        if source.times[frame + 4] - source.times[frame] > .4:
            continue
        pose = source.relative_poses([frame, frame + 4])[1]
        groups[motion_class(pose[:3, 3])].append((frame, pose))
    counts = {'lateral': 44, 'backward': 42, 'forward': 42}
    selected = [case for name, cap in counts.items() for case in spaced(groups[name], cap)]
    if len(selected) != sum(counts.values()):
        raise ValueError('MVSEC flight 4 must supply all motion classes')
    return sorted(selected, key=lambda item: item[0]), {name: len(rows) for name, rows in groups.items()}


def collect(args):
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    if f3:
        raise ValueError('Expected the existing no-F³ geometry')
    rows, coverage = [], {}
    windows = load(args.test)
    cases = defaultdict(list)
    for row in windows:
        if row['sources'] != [row['start'], row['start'] + 4]:
            raise ValueError('MVSEC source frame offsets differ from the 72-window protocol')
        cases[row['flight']].append(row['start'])
    if set(cases) != {f'indoor_flying{i}' for i in range(1,4)} or any(
            len(set(inds)) != len(inds) or len(inds) != 24 for inds in cases.values()):
        raise ValueError('Expected 24 fixed windows for each held-out flight')
    for flight in [*sorted(cases), 'indoor_flying4']:
        name = 'train' if flight == 'indoor_flying4' else 'test'
        with closing(MVSECTemporalGaussianSequence(args.root, flight, args.calibration)) as source:
            if name == 'train':
                records, coverage = training_cases(source)
            else:
                records = [(i, source.relative_poses([i, i+4])[1]) for i in cases[flight]]
            for index, pose in records:
                frames = [index, index + 4]
                elapsed = float(np.diff(source.times[frames])[0])
                packets = [voxelize(source.packet(view, index)) for view in (0, 1)]
                rows.append(dict(domain='mvsec', split=name, sequence=flight, frames=frames,
                                 elapsed_s=elapsed, reference_c2w=pose.tolist(),
                                 features=features(model, steps, packets, elapsed)))
            print(flight, name, len(records), Counter(motion_class(pose[:3, 3]) for _, pose in records), flush=True)
    return dict(weights_sha256=digest(args.weights), test_sha256=digest(args.test),
                calibration_sha256=digest(args.calibration), motion_coverage=coverage, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'weights', 'root', 'calibration', 'test', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = collect(args)
    with args.output.open('x') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
