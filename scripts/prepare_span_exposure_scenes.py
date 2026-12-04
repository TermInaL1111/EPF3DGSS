"""Compose two independently validated adapters on their common frozen model."""

import argparse
import json
from pathlib import Path

import torch

from select_geometry_interpolation import digest


def prepare(span, exposure, original, out):
    candidate = json.loads((span / 'selection.json').read_bytes())
    calibrated = json.loads((exposure / 'selection.json').read_bytes())
    if not calibrated['selected']:
        raise ValueError('Exposure has no validated checkpoint')
    arms = [method for method, eligible in (('short', candidate['selection']['short']['selected']),
                                           ('varying', candidate['varying_selected'])) if eligible]
    if not arms:
        raise ValueError('No validated span checkpoint to compose')
    original_hash = digest(original)
    exposure_path = exposure / 'train/step_012000.pt'
    if (original_hash != calibrated['training']['original']
            or digest(exposure_path) != calibrated['training']['weights']['12000']):
        raise ValueError('The exposure checkpoint or common original differs from selection')
    baseline = torch.load(original, weights_only=True, map_location='cpu')
    color = torch.load(exposure_path, weights_only=True, map_location='cpu')
    if (color['model'].keys() != baseline['model'].keys()
            or any(not torch.equal(color['model'][name], value) for name, value in baseline['model'].items())):
        raise ValueError('Exposure checkpoint changed common backbone or Gaussian weights')
    out.mkdir(parents=True, exist_ok=True)
    output = {}
    for arm in arms:
        source = span / f'{arm}_train/step_012000.pt'
        checks = candidate['checkpoints'][arm]
        if checks['original'] != original_hash or digest(source) != checks['snapshots']['12000']:
            raise ValueError(f'{arm}: wrong base or validation checkpoint')
        residual = torch.load(source, weights_only=True, map_location='cpu')
        if ('gaussian_exposure' in residual or set(residual['model']) - set(baseline['model'])
                != {name for name in residual['model'] if name.startswith('gs_head.feature_residual.')}
                or any(not torch.equal(residual['model'][name], value) for name, value in baseline['model'].items())):
            raise ValueError(f'{arm}: original geometry, colors or Gaussian head changed')
        destination = out / f'{arm}.pt'
        merged = dict(residual, gaussian_exposure=color['gaussian_exposure'])
        if destination.is_file():
            saved = torch.load(destination, weights_only=True, map_location='cpu')
            if (saved.keys() != merged.keys()
                    or any(saved[group].keys() != merged[group].keys() for group in ('model', 'gaussian_exposure'))
                    or any(not torch.equal(saved[group][name], value)
                    for group in ('model', 'gaussian_exposure') for name, value in merged[group].items())
                    or any(saved[key] != merged[key] for key in merged if key not in ('model', 'gaussian_exposure'))):
                raise ValueError(f'{arm}: archived composition differs from the selected tensors')
        else:
            temporary = destination.with_suffix('.tmp')
            torch.save(merged, temporary)
            temporary.replace(destination)
        output[arm] = dict(combined=digest(destination), span=digest(source))
    return dict(original=original_hash, exposure=digest(exposure_path), arms=output,
                validation_manifests=dict(span=digest(span / 'selection.json'), exposure=digest(exposure / 'selection.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('span', 'exposure', 'original', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = prepare(args.span, args.exposure, args.original, args.out)
    target = args.out / 'composition.json'
    payload = json.dumps(result, indent=2) + '\n'
    if target.exists() and target.read_text() != payload:
        raise ValueError('Existing composition hashes changed')
    target.write_text(payload)
