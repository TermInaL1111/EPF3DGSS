"""Audit equal-budget DSEC and EventScape runs for pixel-first Gaussian fusion."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from audit_nvs_504 import RESULTS, ROOT, digest, index, read, scores
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames

WORK = ROOT.parent / 'nvs_pixel_attributes_1207'
ARMS = ('control','pixel')
NEW = {'gs_head.depth_features.weight','gs_head.depth_features.bias','gs_head.fusion_score.weight'}
BASE = ROOT / 'visibility_train/step_012000.pt'


def verify_run(arm, phase):
    folder = WORK/f'{arm}_{phase}'
    cfg = read(folder/'config.json')
    step = 24 if phase=='smoke' else 12000
    count = 4 if phase=='smoke' else 144
    assert cfg['image_size']==504 and cfg['steps']==step and cfg['mse_weight']==1
    assert cfg['validation_only'] and cfg['known_source_intrinsics'] and Path(cfg['init_head'])==BASE
    head_type = cfg.pop('head')
    assert head_type == ('octree_pixel_visibility_only' if arm=='control' else 'octree_pixel_visibility_pixel_attributes')
    cfg.pop('out')
    for record in folder.with_suffix('.inputs.sha256').read_text().splitlines():
        checksum,filename = record.split(maxsplit=1)
        assert digest(Path(filename))==checksum
    weight = folder/f'step_{step:06d}.pt'
    before = torch.load(BASE,map_location='cpu',weights_only=True)['model']
    after = torch.load(weight,map_location='cpu',weights_only=True)
    assert after['head']==head_type and after['image_size']==504 and after['step']==step
    state = after['model']
    assert set(state)==set(before)|(NEW if arm=='pixel' else set())
    changes = {key for key in before if not torch.equal(before[key],state[key])}
    assert changes and all(key.startswith(('gs_head.','geometry_features.','field_features.')) for key in changes)
    steps = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
    assert [row['step'] for row in steps]==list(range(1,step+1))
    assert all(row['mse_loss']>=0 for row in steps)
    if arm=='pixel':
        assert all(state[name].abs().max().item()>0 for name in NEW)
        assert all(any(row.get('parameter_grad_norms',{}).get(name,0)>0 for row in steps[:2]) for name in NEW)
    rows = index(read(folder/f'val_{step:06d}.json'),count)
    report = dict(sha256=digest(weight), steps=step, validation=scores(rows))
    if phase=='smoke':
        replay = index(read(WORK/f'{arm}_replay/val_000000.json'),count)
        assert rows.keys()==replay.keys()
        error = max(abs(rows[i][k]-replay[i][k]) for i in rows for k in ('matched_psnr','zero_psnr'))
        assert error < .002
        report['replay_error_db'] = error
    return report,cfg,[(row['sequence'],row['frame']) for row in steps],rows


def compare_geometry(a,b):
    assert a.keys()==b.keys()
    for key,row in a.items():
        for kind in ('matched','zero'):
            for label in ('gaussian_count','source_depth_pixels'):
                name = f'{kind}_{label}'
                if name in row:
                    assert row[name]==b[key][name]
            for label in ('absrel','metric_absrel','delta1'):
                name = f'{kind}_source_depth_{label}'
                if name in row:
                    assert abs(row[name]-b[key][name])<1e-5


def audit(phase):
    fit = 'smoke' if phase=='smoke' else 'train'
    a,b = (verify_run(arm,fit) for arm in ARMS)
    assert a[1:3]==b[1:3]
    compare_geometry(a[3],b[3])
    result = {'base_sha256':digest(BASE),'control':a[0],'pixel':b[0]}
    if phase=='smoke':
        return result
    result['validation'] = {}
    for domain in ('dsec','eventscape'):
        keys = [k for k in a[3] if k[0].startswith('Town')==(domain=='eventscape')]
        result['validation'][domain] = dict(
            queries=len(keys), control=scores({k:a[3][k] for k in keys}),
            pixel=scores({k:b[3][k] for k in keys}),
            psnr_delta_db={mode:fmean(b[3][k][f'{mode}_psnr']-a[3][k][f'{mode}_psnr'] for k in keys)
                           for mode in ('matched','zero')})
    expected = read(ROOT/'wide_controls/504_validation.json')
    identity = {frames(row) for row in expected['results']}
    wide = {}
    for arm, model in zip(ARMS,(a,b),strict=True):
        report = read(WORK/f'{arm}_train/wide.json')
        assert report['camera_manifest_sha256']==expected['camera_manifest_sha256']
        assert report['weights_sha256']==model[0]['sha256']
        wide[arm] = {frames(row):row for row in report['results']}
        assert len(wide[arm])==len(report['results'])==72 and wide[arm].keys()==identity
    result['wide_delta_db'] = {
        group:{mode:fmean(wide['pixel'][k]['scores'][mode]['psnr']-wide['control'][k]['scores'][mode]['psnr']
                          for k in sorted(identity) if group=='all' or k[-1]>50)
               for mode in ('epf_predicted','epf_zero')}
        for group in ('all','extrapolation')}
    delta = [v['psnr_delta_db']['matched'] for v in result['validation'].values()]
    # Require a useful gain somewhere while protecting both short domains and long-range renders.
    gains = [*delta,result['wide_delta_db']['all']['epf_predicted']]
    result['selected'] = (min(gains)>=-SHORT_PSNR_TOLERANCE and max(gains)>=WIDE_PSNR_MIN_GAIN
                          and result['wide_delta_db']['extrapolation']['epf_predicted']>=-SHORT_PSNR_TOLERANCE)
    if phase=='holdout':
        assert result['selected']
        result['holdout'] = {}
        for domain,count in (('dsec',21),('eventscape',463)):
            reference = index(read(RESULTS/f'external_nvs/epf_pixel_centers_{domain}.json'),count)
            a_test,b_test = (index(read(WORK/f'{arm}_holdout/val_test_{domain}.json'),count) for arm in ARMS)
            assert a_test.keys()==b_test.keys()==reference.keys()
            compare_geometry(a_test,b_test)
            result['holdout'][domain] = dict(control=scores(a_test),pixel=scores(b_test))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train','holdout'))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase),indent=2,allow_nan=False))
