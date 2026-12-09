"""Recompute validation selection from paired runs, with optional evidence archive."""
import argparse
import json
import shutil
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from archive_nvs_504 import copy_run, write_json
from audit_nvs_504 import ROOT, digest, index, read, scores, METRICS
from summarize_depth_gauge import frames
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN

WORK = ROOT.parent / 'ray_heads_1208'
HEADS = dict(control='octree_pixel_visibility_pixel_attributes', heatmap='ray_heatmap', frequency='ray_frequency')


NEXT = dict(depth='ray_depth', gray='ray_gray', joint='ray_joint', supervised='ray_joint')


def audit(work, heads):
    torch.set_num_threads(4)
    reference = read(ROOT/'wide_controls/504_validation.json')
    expected = {frames(r) for r in reference['results']}
    fixed = index(read(ROOT/'visibility_train/val_012000.json'), 144)
    geometry = torch.load(Path(read(work/'control_train/config.json')['geometry_checkpoint']),
                          weights_only=True, map_location='cpu')['model']
    result = {}
    for arm, head in heads.items():
        folder = work/f'{arm}_train'
        cfg = read(folder/'config.json')
        assert cfg.pop('head') == head and Path(cfg.pop('out')) == folder
        assert cfg['validation_only'] and cfg['image_size']==504 and cfg['known_source_intrinsics']
        assert cfg['steps']==12000 and cfg['seed']==11 and not cfg.get('init_head')
        inputs = (work/f'{arm}.inputs.sha256').read_text().splitlines()
        if arm == 'control':
            assert len(inputs)==7
            for line in inputs:
                sha, path = line.split(maxsplit=1)
                assert digest(Path(path)) == sha
        init = read(folder/'initial_parameters.json')
        projections = {k:v for k,v in init.items() if k.startswith(('geometry_features.', 'field_features.'))}
        steps = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in steps]==list(range(1,12001)) and all(r['mse_loss']>=0 for r in steps)
        order = [(r['sequence'],r['frame']) for r in steps]
        weight = folder/'step_012000.pt'
        ck = torch.load(weight, weights_only=True, map_location='cpu')
        assert (ck['step'],ck['head'],ck['image_size'])==(12000,head,504)
        assert all(torch.equal(v,ck['model'][k]) for k,v in geometry.items())
        short = index(read(folder/'val_012000.json'),144)
        assert short.keys()==fixed.keys()
        queries = {k:(r['sources'],r['target']) for k,r in short.items()}
        if arm in NEXT:
            assert cfg.pop('report_source_depth')
            assert cfg.pop('source_raster_weight',0)==(0 if arm=='depth' else .5)
            assert cfg.pop('ray_alpha_weight',0)==(.02 if arm=='supervised' else 0)
            assert cfg.pop('lpips_weight',0)==(.1 if arm=='supervised' else 0)
            if arm!='depth':
                for town in (False,True):
                    assert any(r['aligned_source_pixels']>0 for r in steps if r['sequence'].startswith('Town')==town)
                assert all(r['source_raster_loss']>=0 for r in steps)
            if arm=='supervised':
                assert all(r['ray_alpha_loss']>=0 and r['lpips_loss']>=0 for r in steps)
            seed = read(work/'plane_train/initial_parameters.json')
            assert all(init[k]==v for k,v in seed.items())
            for branch,source in [('disparity','depth'),('radiance','gray')]:
                if arm in (source,'joint','supervised'):
                    reference_init = read(work/f'{source}_train/initial_parameters.json')
                    names = [k for k in reference_init if k.startswith(f'gs_head.{branch}.')]
                    assert names and all(init[k]==reference_init[k] for k in names)
                    assert any(steps[i]['parameter_grad_norms'].get(k,0)>0 for k in names for i in (0,1))
        shared = (cfg,inputs,projections,read(folder/'scale_initialization.json'),order,queries,
                  ck['model']['log_metric_scale'].item())
        if arm=='control':
            baseline = shared
        else:
            assert shared == baseline, [i for i,(a,b) in enumerate(zip(shared,baseline)) if a!=b]
        wide = read(folder/'wide.json')
        assert wide['camera_manifest_sha256']==reference['camera_manifest_sha256']
        assert wide['weights_sha256']==digest(weight)
        rows = {frames(r):r for r in wide['results']}
        assert len(wide['results'])==72 and rows.keys()==expected
        summary = dict(sha256=wide['weights_sha256'], eventscape_updates=sum(s.startswith('Town') for s,_ in order),
                       train_seconds=steps[-1]['elapsed_seconds'])
        for domain, count in [('dsec',27),('eventscape',117)]:
            group = {k:v for k,v in short.items() if k[0].startswith('Town')==(domain=='eventscape')}
            assert len(group)==count
            summary[domain] = scores(group)
        for offset in [None,10,25,40,60]:
            group = [r for k,r in rows.items() if offset is None or k[-1]==offset]
            assert len(group)==(72 if offset is None else 18)
            summary[str(offset or 'wide')] = {
                mode:{m:fmean(r['scores'][key][m] for r in group) for m in METRICS}
                for mode,key in [('matched','epf_predicted'),('zero','epf_zero')]}
        if arm in ('surface','plane','single_budget',*NEXT):
            one = read(work/'heatmap_train/initial_parameters.json')
            assert all(init[k]==v for k,v in one.items())
            assert all(r['matched_gaussian_count']==r['zero_gaussian_count']==192000 for r in short.values())
            summary['delta_vs_heatmap_db'] = {
                k:summary[k]['matched']['psnr']-result['heatmap'][k]['matched']['psnr']
                for k in ('dsec','eventscape','wide','60')}
            summary['extrapolation_coverage'] = {
                m:fmean(r['scores']['epf_predicted'][m] for k,r in rows.items() if k[-1]==60)
                for m in ('mean_alpha','low_fraction','low_mse','covered_mse')}
        result[arm] = summary
        delta = {k:summary[k]['matched']['psnr']-result['control'][k]['matched']['psnr']
                 for k in ('dsec','eventscape','wide','60')}
        if arm in NEXT or arm == 'single_budget':
            summary['delta_vs_octree_db'] = delta
            delta = {k:summary[k]['matched']['psnr']-result['plane'][k]['matched']['psnr']
                     for k in ('dsec','eventscape','wide','60')}
            summary['reference'] = 'plane'
        if arm in NEXT:
            summary['depth'] = {}
            for domain in ('dsec','eventscape'):
                rows_depth = [r for k,r in short.items() if k[0].startswith('Town')==(domain=='eventscape')
                              and r['matched_source_depth_pixels']>0]
                summary['depth'][domain] = {branch: {
                    metric:fmean(r[f'matched_{branch}_depth_{metric}'] for r in rows_depth)
                    for metric in ('metric_absrel','absrel','delta1')}
                    for branch in (('source','render') if arm!='gray' else ('source',))}
        summary['delta_db'] = delta
        summary['selected'] = (min(delta.values())>=-SHORT_PSNR_TOLERANCE and
                               max(delta[k] for k in ('dsec','eventscape','wide'))>=WIDE_PSNR_MIN_GAIN)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--layers',action='store_true')
    parser.add_argument('--refine',action='store_true')
    parser.add_argument('--equal-budget', action='store_true')
    args = parser.parse_args()
    heads = dict(HEADS)
    if args.layers or args.refine or args.equal_budget:
        heads.update(surface='ray_surface',plane='ray_plane')
    if args.equal_budget:
        heads['single_budget'] = 'ray_single_budget'
    if args.refine:
        heads.update(NEXT)
    report = audit(args.work, heads)
    print(json.dumps(report,indent=2,allow_nan=False))
    if args.archive:
        assert not args.archive.exists()
        args.archive.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=args.archive.parent) as tmp:
            stage = Path(tmp)/'final'
            stage.mkdir()
            write_json(stage/'validation.json',report)
            for arm in report:
                if (args.equal_budget and arm != 'single_budget'
                        or args.refine and arm not in NEXT or args.layers and arm in HEADS):
                    continue
                copy_run(stage,f'{arm}_train',args.work)
                shutil.copyfile(args.work/f'{arm}.inputs.sha256',stage/f'{arm}.inputs.sha256')
            files = sorted(p for p in stage.rglob('*') if p.is_file())
            (stage/'archive.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(stage)}\n' for p in files))
            stage.rename(args.archive)
