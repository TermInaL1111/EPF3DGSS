"""Lock disjoint 18-view selection and strict holdout manifests for the Q/K study."""

import argparse
from contextlib import closing
from pathlib import Path
import json

import numpy as np

from eventscape_data import EventScapeArchive
from select_geometry_interpolation import digest
from summarize_visibility_fusion import read_json


def write(path, payload):
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f'{path}: existing locked artifact differs')
        return
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(payload)
    temporary.replace(path)


def eventscape_manifest(path, archive):
    data = read_json(path)
    with closing(EventScapeArchive(archive)) as source:
        if set(data['sequences']) - set(source.sequences):
            raise ValueError(f'{path}: references cross the source archive boundary')
    windows = sum(len(clips) for clips in data['sequences'].values())
    if data['clip_views'] != 18 or data['windows'] != windows:
        raise ValueError(f'{path}: camera reference protocol or clip count changed')
    for seq, rows in data['sequences'].items():
        starts = sorted(map(int, rows))
        if any(b-a < 18 for a,b in zip(starts, starts[1:])):
            raise ValueError(f'{seq}: 18-frame clips overlap within the split')
        for clip in rows.values():
            poses = np.asarray([entry['c2w'] for entry in clip])
            if (poses.shape != (17, 4, 4) or not np.isfinite(poses).all()
                    or not np.allclose(poses[..., 3, :], [0, 0, 0, 1])):
                raise ValueError(f'{seq}: invalid camera poses in locked cohort')
    return data


def lock(run, work, eventscape):
    dsec_frames = run / 'dsec_temporal_geometry_clips.json'
    dsec_nvs = run / 'dsec_wide_nvs/cameras.json'
    dsec_lidar = run / 'dsec_temporal_geometry_lidar.json'
    event_test = run / 'eventscape_rgbd_cameras/geometry_test.json'
    event_val = work / 'eventscape_geometry_validation.json'
    validation = eventscape_manifest(event_val, eventscape / 'Town05_val.zip')
    holdout = eventscape_manifest(event_test, eventscape / 'Town05_test.zip')
    if validation['sequences'].keys() & holdout['sequences'].keys():
        raise ValueError('EventScape 18-frame validation and holdout share a sequence')
    base = read_json(dsec_frames)
    wide = read_json(dsec_nvs)
    poses = read_json(dsec_lidar)['sequences']
    report = dict(eventscape=dict(validation=validation['windows'], strict_holdout=holdout['windows'],
                                  validation_sequences=len(validation['sequences']),
                                  strict_holdout_sequences=len(holdout['sequences'])), dsec={})
    files = [dsec_frames, dsec_nvs, dsec_lidar, event_test, event_val]
    for label, is_validation in (('validation', True), ('holdout', False)):
        sequences = {name: row for name, row in base['sequences'].items()
                     if wide['sequences'][name]['used_as_validation'] == is_validation}
        total = sum(len(row['windows']) for row in sequences.values())
        if total != (201 if is_validation else 6):
            raise ValueError(f'DSEC {label}: expected exactly 201 validation or 6 strict holdout windows')
        for name, row in sequences.items():
            for clip in row['windows']:
                if poses[name][str(clip[0])]['frames'] != clip:
                    raise ValueError(f'{name}/{clip[0]}: fixed frame IDs differ from LiDAR equivalents')
        path = work / f'dsec_geometry_{label}_clips.json'
        write(path, (json.dumps(dict(base, sequences=sequences), indent=2) + '\n').encode())
        files.append(path)
        report['dsec'][label] = dict(windows=total, sequences=list(sequences), sha256=digest(path))
    hashes = {str(path): digest(path) for path in files}
    write(work / 'geometry_inputs.sha256', ''.join(f'{value}  {file}\n' for file,value in hashes.items()).encode())
    write(work / 'geometry_protocol.json', (json.dumps(dict(report, inputs=hashes), indent=2)+'\n').encode())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'work', 'eventscape'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.run, args.work, args.eventscape), indent=2))
