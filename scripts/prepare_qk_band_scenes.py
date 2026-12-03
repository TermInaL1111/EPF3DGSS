"""Audit paired Q/K checkpoints and merge them into the frozen Gaussian scene."""

import argparse
import json
from pathlib import Path

import torch

from qk_band_adapter import BANDS, check_frozen_adapters
from select_geometry_interpolation import digest


def prepare(work, geometry_path, scene_path, phase):
    steps = 24 if phase == 'smoke' else 12000
    snapshots = (24,) if phase == 'smoke' else (4000, 8000, 12000)
    base = torch.load(geometry_path, map_location='cpu', weights_only=True)
    scene = torch.load(scene_path, map_location='cpu', weights_only=True)
    if base['step'] != 20000 or scene['head'] != 'octree_pixel_visibility_only' or scene['f3']:
        raise ValueError('Expected original 20k event geometry and 12k visibility scene')
    if any(not torch.equal(value, scene['model'][key]) for key, value in base['model'].items()):
        raise ValueError('The original scene contains different geometry')
    schedule = None
    config_prior = None
    initial_prior = None
    audit = {}
    for band in BANDS:
        folder = work / f'{band}_{phase}'
        rows = [json.loads(line) for line in (folder / 'train.jsonl').read_text().splitlines()]
        order = [(row['step'], row['sequence'], row['frames'], row['K']) for row in rows]
        if (len(rows) != steps or [row[0] for row in order] != list(range(1, steps + 1))
                or (schedule is not None and schedule != order)):
            raise ValueError('The Q/K bands used different clips, recurrence or step counts')
        schedule = order
        if not any(norm > 0 for row in rows[:2] for norm in row['qk_grad_norms'].values()):
            raise ValueError(f'{band}: no learning signal reached the Q/K branch')
        config = json.loads((folder / 'config.json').read_text())
        comparable = {key: value for key, value in config.items() if key not in ('qk_band', 'out')}
        initialized = (folder / 'initial_adapter_sha256.txt').read_text().strip()
        if (config.get('qk_band') != band or config['schedule_steps'] != steps
                or (config_prior is not None and comparable != config_prior)
                or (initial_prior is not None and initial_prior != initialized)):
            raise ValueError('Q/K arm initialization or training protocol differs')
        config_prior, initial_prior = comparable, initialized
        hashes = {}
        for step in snapshots:
            path = folder / f'step_{step:06d}.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['step'] != step or checkpoint['config'] != config:
                raise ValueError(f'{band}/{step}: training checkpoint does not match the protocol')
            delta = checkpoint['model']
            check_frozen_adapters(base['model'], delta, band)
            hashes[str(step)] = digest(path)
        packed = dict(scene, model=scene['model'] | delta, qk_band=band)
        candidate = folder / 'frozen_scene.pt'
        if candidate.exists():
            old = torch.load(candidate, map_location='cpu', weights_only=True)
            if (old['qk_band'] != band or old['model'].keys() != packed['model'].keys()
                    or any(not torch.equal(value, old['model'][key]) for key, value in packed['model'].items())):
                raise ValueError(f'{candidate}: already contains a different scene')
        else:
            temporary = candidate.with_suffix('.pt.tmp')
            torch.save(packed, temporary)
            temporary.replace(candidate)
        audit[band] = dict(snapshots=hashes, scene_sha256=digest(candidate),
                           initial_adapter_sha256=initialized,
                           matched_initial_validation=json.loads((folder / 'val_000.json').read_text()))
    return dict(phase=phase, original_geometry_sha256=digest(geometry_path), original_scene_sha256=digest(scene_path),
                steps=steps, arms=audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('geometry', type=Path)
    parser.add_argument('scene', type=Path)
    parser.add_argument('phase', choices=('smoke', 'train'))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report = prepare(args.work, args.geometry, args.scene, args.phase)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
