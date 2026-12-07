"""Audit the two original-loss NVS runs on identical short-view queries."""

import argparse
import json
from pathlib import Path

import torch

from audit_nvs_504 import RESULTS, ROOT, compare_resolutions, digest, index, read, scores

WORK = ROOT / 'rgb_objective'


def verify_run(width, phase, run=None, input_manifest=None):
    if run is None:
        run = WORK / f'{width}_{phase}'
    if input_manifest is None:
        input_manifest = WORK / f'{width}.inputs.sha256'
    config = read(run/'config.json')
    steps = 24 if phase=='smoke' else 12000
    count = 4 if phase=='smoke' else 144
    assert config.pop('image_size',224)==width and config['steps']==steps
    assert config['source_view_weight']==.5 and config['rgb_teacher_weight']==.1
    assert config['known_source_intrinsics'] and config['refit_training_scale']
    assert config['validation_only'] and config['head']=='octree_pixel'
    config.pop('out')
    initial = Path(config['init_head'])
    original = torch.load(initial,map_location='cpu',weights_only=True)
    final = run / f'step_{steps:06d}.pt'
    state = torch.load(final,map_location='cpu',weights_only=True)
    assert state.get('image_size',224)==width and state['step']==steps and not state['f3']
    assert state['model'].keys()==original['model'].keys()
    changed = {name.split('.')[0] for name in state['model'] if not torch.equal(
        state['model'][name],original['model'][name])}
    assert 'gs_head' in changed and changed <= {'gs_head','geometry_features','field_features','log_metric_scale'}
    for line in input_manifest.read_text().splitlines():
        sha,path = line.split(maxsplit=1)
        assert digest(Path(path))==sha
    rows = [json.loads(line) for line in (run/'train.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows]==list(range(1,steps+1))
    assert all(row['source_view_loss']>0 and row['rgb_teacher_loss']>0 for row in rows)
    order = [(row['sequence'],row['frame']) for row in rows]
    val = index(read(run/f'val_{steps:06d}.json'),count)
    scale = read(run/'scale_initialization.json')
    assert all(row['sequence'] in config['train'] for row in scale['training_frames'])
    return dict(width=width, steps=steps, weights_sha256=digest(final),
                init_sha256=digest(initial), scale=scale['scale'],validation=scores(val)), config,order,val,scale


def audit(phase, width=None):
    if phase=='smoke':
        return verify_run(width,phase)[0]
    a,b = [verify_run(width,'train') for width in (224,504)]
    assert a[1:3]==b[1:3] and a[3].keys()==b[3].keys()
    assert [(r['sequence'],r['frame']) for r in a[4]['training_frames']]==[
        (r['sequence'],r['frame']) for r in b[4]['training_frames']]
    report = dict(runs=[a[0],b[0]],validation={})
    for domain in ('dsec','eventscape'):
        keys = [k for k in a[3] if k[0].startswith('Town')==(domain=='eventscape')]
        report['validation'][domain] = compare_resolutions((a[3],b[3]),keys)
    if phase=='holdout':
        report['holdout'] = {}
        for domain,count in (('dsec',21),('eventscape',463)):
            expected = index(read(RESULTS/f'external_nvs/epf_pixel_centers_{domain}.json'),count)
            rows = []
            for run in report['runs']:
                folder = WORK / f"{run['width']}_holdout"
                cfg = read(folder/'config.json')
                assert cfg['reference_sources'] and cfg['target_pixel_centers'] and cfg['steps']==0
                assert digest(Path(cfg['init_head']))==run['weights_sha256']
                data = index(read(folder/f'val_test_{domain}.json'),count)
                assert data.keys()==expected.keys()
                rows.append(data)
            report['holdout'][domain] = compare_resolutions(rows,expected)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train','holdout'))
    parser.add_argument('--width',type=int,choices=(224,504))
    args = parser.parse_args()
    if args.phase=='smoke' and args.width is None:
        parser.error('Smoke auditing requires --width')
    print(json.dumps(audit(args.phase,args.width),indent=2,allow_nan=False))
