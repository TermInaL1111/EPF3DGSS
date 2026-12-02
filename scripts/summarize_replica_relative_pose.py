"""Measure signed motion error on unique Replica frame pairs from archived predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dvlt.metric.pose import calculate_auc, compare_translation_by_angle, rotation_angle


def errors(estimates, references):
    rotations = rotation_angle(references[:,:3,:3],estimates[:,:3,:3])
    distance = references[:,:3,3].norm(dim=-1)
    valid = distance >= .001
    signed = torch.rad2deg(compare_translation_by_angle(references[valid,:3,3],estimates[valid,:3,3]))
    if not valid.any():
        raise ValueError('Relative motion has no supported reference direction')
    return dict(
        pairs=len(rotations), direction_pairs=int(valid.sum()), rotation_median_deg=float(rotations.quantile(.5)),
        signed_translation_median_deg=float(signed.quantile(.5)), reversed_count=int((signed>90).sum()),
        auc20=float(calculate_auc(rotations[valid],torch.minimum(signed, 180-signed),20)),
        rotation_deg=rotations.tolist(),
        signed_translation_deg=signed.tolist(),
        direction_valid=valid.tolist(),
    )


def relative(trajectory, i, j):
    # Use the same c2w order as DVLT's pairwise camera metric.
    return torch.as_tensor(np.linalg.solve(trajectory[j],trajectory[i]),dtype=torch.float64)


def summary(pose_clips, epf):
    archive=json.loads(pose_clips.read_text())
    results={}
    for scene, row in archive['results'].items():
        original=json.loads((epf/scene/'results.json').read_text())['trajectory']
        if (row['frames'] != original['frames'] or not np.array_equal(
                row['reference_centers'],np.asarray(original['reference_c2w'])[:,:3,3])):
            raise ValueError(f'Reference trajectory differs for {scene}')
        frames=row['frames']
        reference=np.asarray(original['reference_c2w'])
        stitched=np.asarray(original['predicted_c2w'])
        clips=[(frames.index(clip['start']),np.asarray(clip['predicted_c2w'])) for clip in row['clips']]
        scales={}
        for step in (1,4):
            window, full, truth, pairs=[],[],[],[]
            for first in range(len(frames)-step):
                last=first+step
                candidates=[(min(first-start,start+len(poses)-1-last),start,poses)
                            for start,poses in clips if start<=first and last<start+len(poses)]
                _,start,poses=max(candidates,key=lambda item:item[0])
                window.append(relative(poses,first-start,last-start))
                full.append(relative(stitched,first,last))
                truth.append(relative(reference,first,last))
                pairs.append([frames[first],frames[last]])
            reference_relative=torch.stack(truth)
            scales[str(step)]=dict(
                frame_pairs=pairs,
                short_clip=errors(torch.stack(window),reference_relative),
                stitched=errors(torch.stack(full),reference_relative))
        results[scene]=scales
    return dict(
        truth_motion_floor_m=.001,
        pair_policy='unique pairs; use the clip with the larger margin to its endpoints',
        auc20='DVLT histogram with sign ambiguity; signed direction reported separately',
        weights_sha256=archive['weights_sha256'],results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('pose_clips','epf','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    result=summary(args.pose_clips,args.epf)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
