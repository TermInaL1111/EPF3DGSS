"""Audit matched 504 Gaussian-pyramid training, checkpoint replay and validation."""

import argparse
import json
from pathlib import Path

import torch

from audit_nvs_504 import RESULTS, ROOT, digest, index, read, scores
from summarize_depth_gauge import frames, wide_metrics


def audit(phase, holdout=False):
    work = ROOT / 'pyramid'
    data = {}
    configs = []
    initial_weights = []
    training_orders = []
    scale = []
    validation_ids = []
    geometry = None
    steps = 24 if phase == 'smoke' else 12000
    count = 4 if phase == 'smoke' else 144
    for arm in ('fixed','dynamic'):
        folder = work / f'{arm}_{phase}'
        config = read(folder / 'config.json')
        assert config.pop('fixed_gs_pyramid',False) == (arm=='fixed')
        assert config['image_size']==504 and config['steps']==steps and not config.get('init_head')
        config.pop('out')
        configs.append(config)
        if geometry is None:
            geometry = torch.load(config['geometry_checkpoint'], map_location='cpu', weights_only=True)['model']
        initial_weights.append(read(folder / 'initial_parameters.json'))
        scale.append(read(folder / 'scale_initialization.json'))
        weights = folder / f'step_{steps:06d}.pt'
        state = torch.load(weights,map_location='cpu',weights_only=True)
        assert state['image_size']==504 and state['step']==steps
        assert state.get('fixed_gs_pyramid', False) == (arm=='fixed')
        assert all(torch.equal(value,state['model'][name]) for name,value in geometry.items())
        order = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in order] == list(range(1,steps+1))
        training_orders.append([(r['sequence'],r['frame']) for r in order])
        assert order[0]['grad_norm']>0 and order[-1]['grad_norm']>0
        validation = index(read(folder / f'val_{steps:06d}.json'),count)
        validation_ids.append(set(validation))
        report = dict(weights_sha256=digest(weights), validation=scores(validation))
        if phase=='smoke':
            replay = index(read(work / f'{arm}_replay/val_000000.json'),count)
            assert replay.keys() == validation.keys()
            delta = max(abs(validation[k][name]-replay[k][name]) for k in validation
                        for name in ('matched_psnr','zero_psnr'))
            assert delta < .002
            report['max_replay_error_db'] = delta
        else:
            wide = read(folder / 'wide.json')
            wide_queries = {frames(row):row for row in wide['results']}
            original_wide = read(ROOT / 'wide_controls/504_validation.json')
            assert wide['weights_sha256']==report['weights_sha256']
            assert wide['camera_manifest_sha256']==original_wide['camera_manifest_sha256']
            assert len(wide['results'])==len(wide_queries)==72
            assert wide_queries.keys()=={frames(row) for row in original_wide['results']}
            report['long'] = {group:wide_metrics([row for key,row in wide_queries.items()
                                                 if group=='all' or key[-1]>50])
                              for group in ('all','extrapolation')}
            report['short'] = {domain:scores({key:row for key,row in validation.items()
                                             if key[0].startswith('Town')==(domain=='eventscape')})
                               for domain in ('dsec','eventscape')}
        if holdout:
            check_holdout(work / f'{arm}_holdout',report)
        data[arm] = report
    assert configs[0] == configs[1]
    assert initial_weights[0] == initial_weights[1]
    assert field_prefixes(initial_weights[0]) == {'gs_head','geometry_features','field_features'}
    assert training_orders[0] == training_orders[1]
    assert scale[0] == scale[1] and validation_ids[0] == validation_ids[1]
    return dict(steps=steps, validation_windows=count,
                training_scale=scale[0]['scale'], geometry_sha256=digest(Path(configs[0]['geometry_checkpoint'])),
                initial_sha256=digest(work / f'fixed_{phase}/initial_parameters.json'), arms=data)


def check_holdout(folder,report):
    cfg = read(folder / 'config.json')
    assert not cfg['steps'] and cfg.get('image_size')==504
    assert digest(Path(cfg['init_head'])) == report['weights_sha256']
    short = {}
    for domain,count in (('dsec',21),('eventscape',463)):
        original = index(read(RESULTS / f'external_nvs/epf_pixel_centers_{domain}.json'),count)
        rows = index(read(folder / f'val_test_{domain}.json'),count)
        assert rows.keys() == original.keys()
        short[domain] = scores(rows)
    wide = read(folder/'wide.json')
    assert wide['weights_sha256']==report['weights_sha256']
    assert len(wide['results'])==12 and all(row['sequence']=='thun_00_a' for row in wide['results'])
    report['holdout'] = dict(short=short,wide=wide_metrics(wide['results']))


def field_prefixes(initial):
    return {name.partition('.')[0] for name in initial}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train','holdout'))
    args = parser.parse_args()
    print(json.dumps(audit("train" if args.phase=="holdout" else args.phase,holdout=args.phase=="holdout"),indent=2,allow_nan=False))
