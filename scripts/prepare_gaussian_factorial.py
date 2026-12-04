"""Build four matched scenes with the same color readout and independent adapter toggles."""

import argparse
from pathlib import Path

import torch

from select_geometry_interpolation import digest
from summarize_gaussian_adapters import ARMS
from summarize_visibility_fusion import read_json
from voxel_gaussians import SUBPIXEL_FREQUENCY_HEAD


DONORS = ('subpixel', 'multiscale')
HEADS = {arm: head for arm, (head, _) in ARMS.items()} | {'combined': SUBPIXEL_FREQUENCY_HEAD}
FLAGS = dict(control=(), subpixel=('subpixel',), multiscale=('multiscale',), combined=DONORS)
COLOR_PREFIX = ARMS['control'][1]


def donor_tensors(baseline, candidate, arm):
    head, prefix = ARMS[arm]
    original = baseline['model']
    weights = candidate['model']
    added = {key: value for key, value in weights.items() if key.startswith(prefix)}
    if (candidate['head'] != head or candidate['f3'] != baseline['f3'] or candidate['geometry'] != 'predicted'
            or not added or weights.keys() - added.keys() != original.keys()
            or any(not torch.equal(value, weights[key]) for key, value in original.items()
                   if not key.startswith(COLOR_PREFIX))):
        raise ValueError(f'{arm}: donor does not differ only in its adapter and color head')
    return added


def prepare(root, base, work, smoke, diagnostic=False):
    if not smoke:
        selection = read_json(root / 'selection.json')
        if not diagnostic and not all(selection['gates'][arm]['passes'] for arm in DONORS):
            return dict(eligible=False, reason='The independent models did not both pass validation',
                        selection_sha256=digest(root / 'selection.json'))
    suffix = 'smoke' if smoke else 'train'
    step = 24 if smoke else 12000
    sources = {arm: root / f'{arm}_{suffix}' / f'step_{step:06}.pt' for arm in ARMS}
    if smoke:
        sources['control'] = base
    hashes = {arm: digest(path) for arm, path in sources.items()}
    if not smoke and any(hashes[arm] != selection['summaries'][arm]['weights']['12000'] for arm in ARMS):
        raise ValueError('A composition donor differs from the independently evaluated checkpoint')

    control = torch.load(sources['control'], map_location='cpu', weights_only=True)
    if (control['head'] != ARMS['control'][0] or control['geometry'] != 'predicted' or control.get('qk_band')
            or control.get('depth_gauge') or (not smoke and control['step'] != step)):
        raise ValueError('Expected the matched color-only visibility scene')
    tensors = {}
    for arm in DONORS:
        candidate = torch.load(sources[arm], map_location='cpu', weights_only=True)
        if candidate['step'] != step:
            raise ValueError(f'{arm}: donor step changed')
        tensors[arm] = donor_tensors(control, candidate, arm)

    work.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for arm, flags in FLAGS.items():
        weights = dict(control['model'])
        for flag in flags:
            weights.update(tensors[flag])
        path = work / f'{arm}.pt'
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if (saved['head'] != HEADS[arm] or saved['model'].keys() != weights.keys()
                    or any(not torch.equal(value, saved['model'][key]) for key, value in weights.items())):
                raise ValueError(f'{path}: scene differs from the locked composition')
        else:
            tmp = path.with_suffix('.pt.tmp')
            torch.save(dict(control, head=HEADS[arm], model=weights), tmp)
            tmp.replace(path)
        scenes[arm] = dict(head=HEADS[arm], sha256=digest(path), enabled=flags)
    return dict(eligible=True, diagnostic_only=diagnostic, donor_step=step, sources=hashes, scenes=scenes,
                color_source='original' if smoke else 'matched_color_control',
                selection_sha256=None if smoke else digest(root / 'selection.json'))


if __name__ == '__main__':
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'base', 'work', 'out'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--diagnostic', action='store_true')
    args = parser.parse_args()
    result = prepare(args.root, args.base, args.work, args.smoke, args.diagnostic)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
