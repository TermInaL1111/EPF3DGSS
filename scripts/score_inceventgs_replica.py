"""Replay official Replica images and trajectories against the EPF query cohort."""

import argparse
import json
from pathlib import Path
import re
from statistics import fmean

import cv2
import numpy as np
import torch

from evaluate_replica_epf import digest
from evaluate_inceventgs_pair import score_views
from image_metrics import PerceptualMetrics
from scripts.review_inceventgs_archive import sim3_errors


@torch.inference_mode()
def score(workspace, scene, epf):
    registered = json.loads((workspace / 'cohort.json').read_text())
    reference = json.loads(epf.read_text())
    if (digest(epf) != registered['epf_evaluation_sha256'] or
            digest(workspace / 'config.yaml') != registered['resolved_config_sha256']):
        raise ValueError('Replica pairing manifest differs from the locked inputs')
    frames = registered['query_frames']
    if frames != [row['target_frame'] for row in reference['rows']]:
        raise ValueError('Query frames differ from the archived EPF result')
    selected = workspace / 'event_only'
    track_count = len(reference['trajectory']['frames'])
    poses = {key: f'pose_file_{key}_BA_f{track_count:03}_whole.txt' for key in ('est','gt')}
    paths = {key: selected / 'global_BA' / name for key,name in poses.items()}
    centers = {key: np.loadtxt(path).reshape(-1, 3, 4)[:, :, 3] for key, path in paths.items()}
    original = np.asarray(reference['trajectory']['reference_c2w'])[:, :3, 3]
    if centers['gt'].shape != original.shape or centers['est'].shape != original.shape:
        raise ValueError('IncEventGS and EPF trajectory cohorts differ')
    reference_errors, scale = sim3_errors(centers['gt'], original)
    if reference_errors.max() >= 1e-5 or abs(scale-1) >= 1e-5:
        raise ValueError('IncEventGS reference trajectory differs from the EPF timestamps')
    errors, scale = sim3_errors(centers['est'], centers['gt'])
    images = sorted((scene / 'images').glob('*.jpg'))
    observed = {}
    for path in (selected / 'img_eval/est').glob('*.jpg'):
        match = re.fullmatch(r'f(\d+)_([\d.]+)s\.jpg', path.name)
        if match is None or int(match[1]) in observed:
            raise ValueError(f'Unexpected IncEventGS query file: {path.name}')
        observed[int(match[1])] = path
    if set(observed) != set(frames):
        raise ValueError('IncEventGS export has missing or extra query frames')
    ground_truth, rendered = [], []
    rendered_hashes, target_hashes = {}, {}
    for frame in frames:
        path = observed[frame]
        target_hashes[str(frame)] = digest(images[frame])
        if digest(selected / 'img_eval/gt' / path.name) != target_hashes[str(frame)]:
            raise ValueError(f'Target image does not match the common dataset frame {frame}')
        expected, prediction = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (images[frame], path))
        if any(p is None or list(p.shape[::-1]) != reference['resolution'] for p in (expected, prediction)):
            raise ValueError(f'Unexpected raster size at frame {frame}')
        ground_truth.append(expected)
        rendered.append(prediction)
        rendered_hashes[str(frame)] = digest(path)
    target = torch.from_numpy(np.stack(ground_truth))
    prediction = torch.from_numpy(np.stack(rendered)).float() / 255
    rows, summary, brightness, aligned = score_views(prediction, target, PerceptualMetrics('cpu'))

    for idx in (0, len(rows)//2, len(rows)-1):
        pixels = torch.cat((target[idx], prediction[idx]*255, aligned[idx]*255), dim=1)
        if not cv2.imwrite(str(workspace / f'inc_frame{frames[idx]:06}.png'), pixels.round().byte().numpy()):
            raise OSError(f'Could not save paired Replica frame {frames[idx]}')
    report = dict(
        cohort_sha256=digest(workspace/'cohort.json'), camera='upstream interpolated predicted query poses',
        reference_target='same Replica images and query timestamps as EPF',
        protocol='official fitting span; queries are interleaved; grayscale decoded from official JPG renders',
        timing=(workspace/'runtime.log').read_text().strip(),
        scores=summary, brightness=brightness,
        rows=[dict(frame=frame, **row) for frame,row in zip(frames,rows,strict=True)],
        render_sha256=rendered_hashes, target_sha256=target_hashes,
        trajectory=dict(files=poses, sha256={key:digest(path) for key,path in paths.items()}, frames=len(errors),
                        reference_max_residual_m=float(reference_errors.max()),
                        errors_m=errors.tolist(), sim3_scale=scale, ate_m=fmean(errors**2)**0.5),
    )
    with (workspace / 'scores.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('workspace','scene','epf'):
        parser.add_argument(name, type=Path)
    score(**vars(parser.parse_args()))
