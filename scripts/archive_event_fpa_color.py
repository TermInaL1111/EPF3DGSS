"""Verify a frequency-gated color retrain against the matched 2k control."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import torch

from summarize_visibility_fusion import compare, indexed, read_json
from verify_color_only_training import digest


COLOR = 'gs_head.color_head.'
FREQUENCY = 'gs_head.color_frequency.'


def schedule(folder):
    with (folder / 'train.jsonl').open() as stream:
        return [(r['step'], r['sequence'], r['frame']) for r in map(json.loads, stream)]


def compare_run(fpa, control, backups):
    runs = (fpa, control)
    first, second = [read_json(run / 'config.json') for run in runs]
    shared = [{key: value for key, value in config.items() if key not in ('head', 'out')}
              for config in (first, second)]
    if (first['head'] != 'octree_pixel_visibility_fpa' or second['head'] != 'octree_pixel_visibility_only'
            or shared[0] != shared[1]
            or first['steps'] != 2000 or first['val_limit'] != 144):
        raise ValueError('Training differs beyond the frequency adapter')
    fpa_steps, control_steps = map(schedule, runs)
    if fpa_steps != control_steps or [r[0] for r in fpa_steps] != list(range(1, 2001)):
        raise ValueError('Steps or training windows differ')
    initial_path = Path(first['init_head'])
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)['model']
    weights = {}
    for step in (1000, 2000):
        path = fpa / f'step_{step:06}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        added = sorted(state['model'].keys() - initial.keys())
        changed = sorted(k for k in initial if k in state['model']
                         and not torch.equal(initial[k], state['model'][k]))
        if (state['step'] != step or not initial.keys() <= state['model'].keys()
                or not changed or any(not k.startswith(COLOR) for k in changed)
                or not added or any(not k.startswith(FREQUENCY) for k in added)):
            raise ValueError('The FPA run modified frozen geometry or Gaussian attributes')
        file_hash = digest(path)
        if file_hash != digest(backups / path.name):
            raise ValueError('FPA backup does not match the scored checkpoint')
        weights[str(step)] = dict(sha256=file_hash, updated=changed, added=added,
                                  frequency_gain=float(state['model'][f'{FREQUENCY}gain']))

    tables = {}
    for name, root, step in (('average', control, 0), ('fpa_start', fpa, 0),
                             ('control', control, 2000), ('fpa', fpa, 2000)):
        tables[name] = indexed(read_json(root / f'val_{step:06}.json'), 'sequence', 'frame')
    baseline = tables['average']
    if any(table.keys() != baseline.keys() for table in tables.values()):
        raise ValueError('Validation identities differ')
    if any(row[f'{condition}_gaussian_count'] != baseline[k][f'{condition}_gaussian_count']
           for table in tables.values() for k, row in table.items() for condition in ('matched', 'zero')):
        raise ValueError('Measured Gaussian allocation changed')
    initial_max_drift = max(abs(row[metric] - baseline[k][metric])
                            for k, row in tables['fpa_start'].items()
                            for metric in ('matched_psnr', 'zero_psnr', 'matched_ssim', 'zero_ssim',
                                           'matched_lpips_vgg', 'matched_lpips_alex'))
    if initial_max_drift > .002:
        raise ValueError('The initialized FPA differs from the original head')
    results = {}
    for domain, count in (('dsec', 27), ('eventscape', 117)):
        subset = {name: {k: row for k, row in values.items() if ('Town' in k[0]) == (domain == 'eventscape')}
                  for name, values in tables.items()}
        if len(subset['average']) != count:
            raise ValueError(f'{domain}: wrong validation sample count')
        score = compare(subset, ('matched', 'zero'))
        results[domain] = score
    return dict(windows=144, steps=2000, initial_sha256=digest(initial_path), weights=weights,
                matched_control_sha256=digest(control / 'step_002000.pt'),
                initial_max_drift=initial_max_drift, validation=results)


def archive(fpa, control, backups, out):
    result = compare_run(fpa, control, backups)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        for name in ('config.json', 'train.jsonl', 'val_000000.json', 'val_002000.json',
                     'preview_000000.png', 'preview_002000.png'):
            copy2(fpa / name, stage / name)
        (stage / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('fpa', 'control', 'backups', 'out'):
        parser.add_argument(arg, type=Path)
    archive(**vars(parser.parse_args()))
