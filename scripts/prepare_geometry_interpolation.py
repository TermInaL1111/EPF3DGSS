"""Interpolate only Event-DVLT adapters, preserving the fitted Gaussian head."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch


FRACTIONS = {'original': 0., 'blend125': .125, 'blend250': .25, 'blend500': .5, 'refined': 1.}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def prepare(original_path, refined_path, scene_path, out):
    original, refined, scene = [torch.load(path, map_location='cpu', weights_only=True)
                                for path in (original_path, refined_path, scene_path)]
    base, warm = original['model'], refined['model']
    if (original['step'] != 20000 or refined['step'] != 2000 or not base or base.keys() != warm.keys()
            or scene['step'] != 12000 or original['config']['train'] != refined['config']['train']
            or original['config']['f3'] or refined['config']['f3'] or scene['f3']
            or scene['head'] != 'octree_pixel_visibility_only'):
        raise ValueError('Expected the paired models and the original visibility head')
    for name, tensor in base.items():
        changed = warm[name]
        if (tensor.shape != changed.shape or tensor.dtype != changed.dtype or not tensor.is_floating_point()
                or not torch.isfinite(tensor).all() or not torch.isfinite(changed).all()
                or not torch.equal(scene['model'][name], tensor)):
            raise ValueError(f'Unexpected tensor or scene mismatch at {name}')
    report = {'inputs': {key: digest(path) for key, path in
                         zip(('original', 'refined', 'scene'), (original_path, refined_path, scene_path), strict=True)},
              'arms': {}}
    out.mkdir(parents=True, exist_ok=True)
    for name, fraction in FRACTIONS.items():
        work = out / name
        work.mkdir(exist_ok=True)
        geometry = base if fraction == 0 else warm if fraction == 1 else {
            key: tensor.lerp(warm[key], fraction) for key, tensor in base.items()}
        checkpoint = original if fraction == 0 else refined
        if 0 < fraction < 1:
            checkpoint = dict(model=geometry, step=refined['step'], config=refined['config'])
        torch.save(checkpoint, work / 'geometry.pt')
        torch.save(dict(scene, model=scene['model'] | geometry), work / 'scene.pt')
        report['arms'][name] = {'fraction': fraction, 'geometry_sha256': digest(work / 'geometry.pt'),
                                'scene_sha256': digest(work / 'scene.pt')}
    (out / 'weights.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'refined', 'scene', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.original, args.refined, args.scene, args.out)
