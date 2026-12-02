"""Audit the paired color-only experiment and lock a source-supervised candidate."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch

from summarize_attribute_supervision import manifest_windows
from summarize_visibility_fusion import compare, indexed, read_json

ARMS = ('control','source')
DOMAINS = ('dsec','eventscape')
STEPS = 2000


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def verify_checkpoint(path, initial):
    state = torch.load(path,map_location='cpu',weights_only=True)['model']
    if state.keys() != initial.keys():
        raise ValueError(f'Checkpoint keys changed for {path}')
    changed = [name for name in initial if not torch.equal(state[name],initial[name])]
    if not changed or any(not name.startswith('gs_head.color_head.') for name in changed):
        raise ValueError(f'Checkpoint did not update only the color head: {path}')
    return dict(sha256=digest(path), changed=changed)


def select(root):
    configs = {arm: read_json(root/arm/'config.json') for arm in ARMS}
    control, source = (configs[arm].copy() for arm in ARMS)
    control.pop('out')
    source.pop('out')
    if (source.pop('leaf_color_weight') != .5 or source != control or control['steps'] != STEPS
            or control['val_limit'] != 144 or not control['color_head_only'] or not control['validation_only']):
        raise ValueError('Expected matched color-only settings')
    checkpoint = Path(control['init_head'])
    initial = torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    valid_train = set.union(*(manifest_windows(control,domain,'train') for domain in DOMAINS))
    checkpoints, tables = {}, {}
    order = None
    for arm in ARMS:
        folder = root/arm
        with (folder/'train.jsonl').open() as stream:
            rows = list(map(json.loads,stream))
        keys = [(row['sequence'],row['frame']) for row in rows]
        if ([row['step'] for row in rows] != list(range(1,STEPS+1)) or set(keys) - valid_train
                or len(set(keys)) != STEPS or (order is not None and keys != order)):
            raise ValueError(f'Training schedule drift: {arm}')
        if arm == 'source' and not any('source_leaf_color_loss' in row for row in rows):
            raise ValueError('No source colors contributed supervision')
        order = keys
        checkpoints[arm] = {step: verify_checkpoint(folder/f'step_{step:06}.pt',initial)
                            for step in (1000,STEPS)}
        for step in (0,STEPS):
            tables[arm,step] = indexed(read_json(folder/f'val_{step:06}.json'),'sequence','frame')

    validation = {}
    for domain in DOMAINS:
        eligible = manifest_windows(control,domain,'val')
        def subset(table):
            return {key: row for key,row in table.items() if key in eligible}
        result = compare({'average':subset(tables['control',0]),
                          **{arm:subset(tables[arm,STEPS]) for arm in ARMS}}, ('matched','zero'))
        fixed_start = compare({'average':subset(tables['control',0]),
                               'source_start':subset(tables['source',0])}, ('matched','zero'))
        if any(abs(value['delta']) > .001 for value in fixed_start['vs_average']['source_start'].values()):
            raise ValueError(f'Validation paths differ before training: {domain}')
        validation[domain] = result
    if sum(r['windows'] for r in validation.values()) != 144:
        raise ValueError('Expected the full frozen validation cohort')
    selected = all(
        scores['means']['source']['matched']['psnr'] > scores['means'][arm]['matched']['psnr']
        and scores['means']['source']['matched']['lpips_vgg'] <= scores['means'][arm]['matched']['lpips_vgg'] + .005
        for scores in validation.values() for arm in ('average','control')
    )
    return dict(selected='source' if selected else 'initial', validation=validation,
                frozen_geometry_sha256=digest(Path(control['geometry_checkpoint'])),
                initial_sha256=digest(checkpoint), checkpoints=checkpoints)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    document=select(args.root)
    with args.output.open('x') as stream:
        json.dump(document,stream,indent=2,allow_nan=False)
        stream.write('\n')
