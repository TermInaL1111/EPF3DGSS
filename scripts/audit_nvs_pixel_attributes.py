"""Audit matched DSEC and EventScape experiments for Gaussian head variants."""

import argparse
import json
from pathlib import Path
from math import log10
from statistics import fmean

import torch

from audit_nvs_504 import RESULTS, ROOT, digest, index, read, scores
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames

WORK = ROOT.parent / 'nvs_pixel_attributes_1207'
HEADS = {
    'control': 'octree_pixel_visibility_only',
    'pixel': 'octree_pixel_visibility_pixel_attributes',
    'sparse': 'octree_pixel_visibility_sparse_context',
    'appearance_control': 'octree_pixel_visibility_only',
    'appearance': 'octree_pixel_visibility_event_appearance',
}
NEW = {
    'control': set(),
    'pixel': {'gs_head.depth_features.weight','gs_head.depth_features.bias','gs_head.fusion_score.weight'},
    'sparse': {f'gs_head.neighborhood.residual.{layer}.{param}'
               for layer in (0, 2) for param in ('weight', 'bias')},
    'appearance_control': set(),
    'appearance': {f'gs_head.event_appearance.{layer}.{param}'
                   for layer in ('stem', 'context.0', 'context.2', 'logit') for param in ('weight', 'bias')},
}
BASE = ROOT / 'visibility_train/step_012000.pt'


def verify_run(arm, phase, width=504, work=WORK):
    folder = work/f'{arm}_{phase}'
    cfg = read(folder/'config.json')
    step = 24 if phase=='smoke' else 12000
    count = 4 if phase=='smoke' else 144
    appearance_supervision = arm in ('appearance_control', 'appearance')
    assert cfg.get('image_size', 224)==width and cfg['steps']==step and cfg['mse_weight']==1
    assert cfg.get('source_raster_weight', 0) == (.5 if appearance_supervision else 0)
    assert cfg['validation_only'] and cfg['known_source_intrinsics'] and Path(cfg['init_head'])==BASE
    head_type = cfg.pop('head')
    assert head_type == HEADS[arm]
    cfg.pop('out')
    for record in folder.with_suffix('.inputs.sha256').read_text().splitlines():
        checksum,filename = record.split(maxsplit=1)
        assert digest(Path(filename))==checksum
    weight = folder/f'step_{step:06d}.pt'
    before = torch.load(BASE,map_location='cpu',weights_only=True)['model']
    after = torch.load(weight,map_location='cpu',weights_only=True)
    assert after['head']==head_type and after.get('image_size', 224)==width and after['step']==step
    state = after['model']
    assert set(state)==set(before)|NEW[arm]
    changes = {key for key in before if not torch.equal(before[key],state[key])}
    assert changes and all(key.startswith(('gs_head.','geometry_features.','field_features.')) for key in changes)
    steps = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
    assert [row['step'] for row in steps]==list(range(1,step+1))
    assert all(row['mse_loss']>=0 for row in steps)
    if appearance_supervision:
        assert all(row['source_raster_loss'] >= 0 for row in steps)
        for eventscape in (False, True):
            assert any(row['aligned_source_pixels'] > 0 for row in steps
                       if row['sequence'].startswith('Town') == eventscape)
    gradients = {name: max(row.get('parameter_grad_norms', {}).get(name, 0) for row in steps[:2])
                 for name in sorted(NEW[arm])}
    assert all(state[name].abs().max().item() > 0 and gradient > 0 for name, gradient in gradients.items())
    rows = index(read(folder/f'val_{step:06d}.json'),count)
    report = dict(sha256=digest(weight), steps=step, validation=scores(rows))
    if phase=='smoke':
        replay = index(read(work/f'{arm}_replay/val_000000.json'),count)
        assert rows.keys()==replay.keys()
        error = max(abs(rows[i][k]-replay[i][k]) for i in rows for k in ('matched_psnr','zero_psnr'))
        assert error < .002
        report['replay_error_db'] = error
        report['new_parameter_max_gradient_first_two_steps'] = gradients
    order = [(row['sequence'], row['frame'], row.get('aligned_source_pixels')) for row in steps]
    return report, cfg, order, rows


def compare_geometry(a,b):
    assert a.keys()==b.keys()
    for key,row in a.items():
        for field in ('sources', 'target'):
            if field in row:
                assert row[field] == b[key][field]
        for kind in ('matched','zero'):
            for label in ('gaussian_count','source_depth_pixels'):
                name = f'{kind}_{label}'
                if name in row:
                    assert row[name]==b[key][name]
            for label in ('absrel','metric_absrel','delta1'):
                name = f'{kind}_source_depth_{label}'
                if name in row:
                    assert abs(row[name]-b[key][name])<1e-5


def source_gray_scores(control, candidate, keys, mode):
    metric = f'{mode}_source_raster'
    a = [control[key][metric] for key in keys]
    b = [candidate[key][metric] for key in keys]
    for first, second in zip(a, b, strict=True):
        assert all(first[name] == second[name] for name in ('pixels', 'horizontal_pairs', 'vertical_pairs'))

    def score(rows):
        pixels = sum(sum(row['pixels']) for row in rows)
        assert pixels > 0
        mse = sum(sum(row['squared_error']) for row in rows) / pixels
        return dict(psnr=-10 * log10(max(mse, 1e-12)), aligned_pixels=pixels)

    return score(a), score(b)


def audit(phase, candidate='pixel', width=504, work=WORK):
    fit = 'smoke' if phase=='smoke' else 'train'
    arms = ('appearance_control' if candidate == 'appearance' else 'control', candidate)
    a,b = (verify_run(arm,fit,width,work) for arm in arms)
    assert a[1:3]==b[1:3]
    compare_geometry(a[3],b[3])
    result = {'base_sha256':digest(BASE),'control':a[0],candidate:b[0]}
    if phase=='smoke':
        if candidate in ('sparse', 'appearance'):
            initial_a, initial_b = (index(read(work/f'{arm}_smoke/val_000000.json'), 4) for arm in arms)
            compare_geometry(initial_a, initial_b)
            error = max(abs(initial_a[i][k] - initial_b[i][k])
                        for i in initial_a for k in ('matched_psnr', 'zero_psnr'))
            assert error < .002
            result['initial_control_error_db'] = error
        return result
    short_reference = index(read(BASE.with_name('val_012000.json')), 144)
    assert a[3].keys() == short_reference.keys()
    result['validation'] = {}
    for domain in ('dsec','eventscape'):
        keys = [k for k in a[3] if k[0].startswith('Town')==(domain=='eventscape')]
        result['validation'][domain] = dict(
            queries=len(keys), control=scores({k:a[3][k] for k in keys}),
            **{candidate:scores({k:b[3][k] for k in keys})},
            psnr_delta_db={mode:fmean(b[3][k][f'{mode}_psnr']-a[3][k][f'{mode}_psnr'] for k in keys)
                           for mode in ('matched','zero')})
        if candidate == 'appearance':
            result['validation'][domain]['aligned_source_gray'] = {}
            for mode in ('matched', 'zero'):
                first, second = source_gray_scores(a[3], b[3], keys, mode)
                result['validation'][domain]['aligned_source_gray'][mode] = dict(control=first, appearance=second)
    expected = read(ROOT/f'wide_controls/{width}_validation.json')
    identity = {frames(row) for row in expected['results']}
    wide = {}
    for arm, model in zip(arms,(a,b),strict=True):
        report = read(work/f'{arm}_train/wide.json')
        assert report['camera_manifest_sha256']==expected['camera_manifest_sha256']
        assert report['weights_sha256']==model[0]['sha256']
        wide[arm] = {frames(row):row for row in report['results']}
        assert len(wide[arm])==len(report['results'])==72 and wide[arm].keys()==identity
    result['wide_delta_db'] = {
        group:{mode:fmean(wide[candidate][k]['scores'][mode]['psnr']-wide[arms[0]][k]['scores'][mode]['psnr']
                          for k in sorted(identity) if group=='all' or k[-1]>50)
               for mode in ('epf_predicted','epf_zero')}
        for group in ('all','extrapolation')}
    result['wide_scores'] = {
        arm: {
            group: {mode: {metric: fmean(rows[k]['scores'][mode][metric]
                                        for k in sorted(identity) if group == 'all' or k[-1] > 50)
                           for metric in ('psnr', 'ssim', 'lpips_vgg')}
                    for mode in ('epf_predicted', 'epf_zero')}
            for group in ('all', 'extrapolation')
        } for arm, rows in wide.items()
    }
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
            a_test,b_test = (index(read(work/f'{arm}_holdout/val_test_{domain}.json'),count) for arm in arms)
            assert a_test.keys()==b_test.keys()==reference.keys()
            compare_geometry(a_test,b_test)
            result['holdout'][domain] = {'control':scores(a_test),candidate:scores(b_test)}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train','holdout'))
    parser.add_argument('--candidate', choices=('pixel', 'sparse', 'appearance'), default='pixel')
    parser.add_argument('--width', type=int, choices=(224, 504), default=504)
    parser.add_argument('--work', type=Path, default=WORK)
    args = parser.parse_args()
    print(json.dumps(audit(args.phase, args.candidate, args.width, args.work),indent=2,allow_nan=False))
