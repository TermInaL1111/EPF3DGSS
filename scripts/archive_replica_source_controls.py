"""Archive source-pose and source-appearance interventions on the Replica cohorts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2

from archive_replica_epf import SCENES


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def archive(live, baseline, out):
    scenes = {}
    for scene in SCENES:
        source = live / scene
        reference, audit = (read(folder / scene / 'results.json') for folder in (baseline,live))
        for key in ('weights_sha256','config_sha256','timestamp_sha256','reference_pose_sha256','events_sha256'):
            if reference[key] != audit[key]:
                raise ValueError(f'{scene}: changed {key}')
        controls = read(source / 'source_controls.json')
        reference_frames = [r['target_frame'] for r in reference['rows']]
        if controls['frames'] != reference_frames or controls['frames'] != [r['target_frame'] for r in audit['rows']]:
            raise ValueError(f'{scene}: changed query frames')
        deviations = [
            abs(r[mode][metric] - result[mode][metric])
            for r,result in zip(reference['rows'],audit['rows'],strict=True)
            for mode in ('direct_grayscale','log_affine_grayscale') for metric in r[mode]
        ]
        if max(deviations) > .001:
            raise ValueError(f'{scene}: original render mismatch')
        arms = {name: value['scores'] for name,value in controls['controls'].items()}
        scenes[scene] = dict(
            queries=len(reference_frames), original=controls['baseline'], controls=arms,
            max_reference_error=max(deviations), baseline_sha256=file_hash(baseline/scene/'results.json'))
    for scene in scenes:
        target = out / scene
        target.mkdir(parents=True,exist_ok=True)
        for name in ('source_controls.json','source_controls.png','results.json'):
            copy2(live/scene/name,target/name)
    with (out/'comparison.json').open('x') as stream:
        json.dump(scenes,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('live','baseline','out'):
        parser.add_argument(field,type=Path)
    archive(**vars(parser.parse_args()))
