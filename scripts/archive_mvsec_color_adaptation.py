"""Replay and archive the paired APS color-supervision experiment on MVSEC."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import torch

from mvsec_gaussian_data import MVSECTemporalGaussianSequence
from scripts.collect_motion_readout import digest, load
from summarize_visibility_fusion import compare, indexed
from verify_color_only_training import verify_checkpoint


ARMS = ('render_only', 'source_aps')
STEPS = 1000


def verify(run, reference, backup):
    configs = {arm: load(run / arm / 'config.json') for arm in ARMS}
    control, source = (configs[arm].copy() for arm in ARMS)
    control.pop('out')
    source.pop('out')
    if (source.pop('leaf_color_weight') != .5 or source != control or control['steps'] != STEPS
            or not control['color_head_only'] or not control['validation_only']
            or control['train'] != ['indoor_flying4'] or control['val'] != ['indoor_flying4']):
        raise ValueError('Expected the same internally validated flight-4 settings')

    flight = control['train'][0]
    with closing(MVSECTemporalGaussianSequence(Path(control['root']), flight,
                                              Path(control['mvsec_calibration']))) as sequence:
        frames = sequence.indices
    boundary = int(len(frames) * (1 - control['mvsec_validation_tail']))
    allowed = [frame for frame in frames[:boundary] if frame + 4 < frames[boundary] - 18]
    expected = []
    generator = torch.Generator().manual_seed(control['seed'])
    while len(expected) < STEPS:
        expected.extend(allowed[int(i)] for i in torch.randperm(len(allowed), generator=generator))
    validations = {}
    initial = Path(control['init_head'])
    tensors = torch.load(initial, map_location='cpu', weights_only=True)['model']
    checkpoints = {}
    source_supervised_steps = 0
    for arm in ARMS:
        directory = run / arm
        with (directory / 'train.jsonl').open() as stream:
            schedule = [json.loads(line) for line in stream]
        if ([(r['step'], r['sequence'], r['frame']) for r in schedule]
                != [(i + 1, flight, frame) for i, frame in enumerate(expected[:STEPS])]):
            raise ValueError(f'{arm}: unexpected training schedule')
        if arm == 'source_aps':
            source_supervised_steps = sum('source_leaf_color_loss' in row for row in schedule)
            if not source_supervised_steps:
                raise ValueError('No step had usable APS color labels')
        checkpoints[arm] = {}
        for step in (500, STEPS):
            file = f'step_{step:06}.pt'
            current = verify_checkpoint(directory / file, tensors)
            if current['sha256'] != digest(backup / arm / file):
                raise ValueError(f'{arm}: checkpoint backup differs at {step}')
            checkpoints[arm][step] = current
        for step in (0, STEPS):
            rows = indexed(load(directory / f'val_{step:06}.json'), 'sequence', 'frame')
            if len(rows) != 24 or any(seq != flight or frame < frames[boundary] for seq, frame in rows):
                raise ValueError(f'{arm}: validation overlaps training')
            validations[arm, step] = rows
    initial_values = compare({'average': validations['render_only', 0],
                              'source': validations['source_aps', 0]}, ('matched', 'zero'))
    if any(abs(value['delta']) > .002 for value in initial_values['vs_average']['source'].values()):
        raise ValueError('Arms have different initial validation results')
    validation = compare({'average': validations['render_only', 0],
                          **{arm: validations[arm, STEPS] for arm in ARMS}},
                         ('matched', 'zero'))

    baseline = indexed(load(reference), 'flight', 'start')
    revised = {arm: indexed(load(run / f'{arm}.test.json'), 'flight', 'start') for arm in ARMS}
    for arm, rows in revised.items():
        if rows.keys() != baseline.keys() or len(rows) != 72:
            raise ValueError(f'{arm}: test cohort changed')
        for identity, row in rows.items():
            original = baseline[identity]
            if any(row[key] != original[key] for key in ('sources', 'target', 'query_raster_intrinsics')):
                raise ValueError(f'{arm}: test camera changed at {identity}')
            for mode in ('matched', 'zero'):
                if abs(row[mode]['rotation_deg'] - original[mode]['rotation_deg']) > .003:
                    raise ValueError(f'{arm}: frozen geometry changed at {identity}')
    tests = {'average': baseline, **revised}
    return dict(initial_sha256=digest(initial), calibration_sha256=digest(Path(control['mvsec_calibration'])),
                frozen_geometry_sha256=digest(Path(control['geometry_checkpoint'])),
                reference_sha256=digest(reference), checkpoints=checkpoints, steps=STEPS,
                train_windows=len(allowed), validation_start_frame=frames[boundary], validation=validation,
                source_supervised_steps=source_supervised_steps,
                heldout=compare(tests, ('matched','zero')),
                per_flight={name: compare({arm: {k: r for k, r in table.items() if k[0] == name}
                                           for arm, table in tests.items()}, ('matched','zero'))
                            for name in sorted({k[0] for k in baseline})})


def archive(run, reference, backup, output):
    result = verify(run, reference, backup)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        for arm in ARMS:
            dest = stage / arm
            dest.mkdir()
            for file in ('config.json', 'train.jsonl', 'val_000000.json', 'val_001000.json',
                         'preview_000000.png', 'preview_001000.png'):
                copy2(run / arm / file, dest / file)
            copy2(run / f'{arm}.test.json', dest / 'test.json')
        with (stage / 'comparison.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'reference', 'backup', 'output'):
        parser.add_argument(name, type=Path)
    archive(**vars(parser.parse_args()))
