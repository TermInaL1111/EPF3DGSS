"""Archive EPF's five Replica runs and verify the two historical trajectory matches."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import fmean, median

import numpy as np
import yaml

from review_inceventgs_archive import sim3_errors


SCENES = ('office0', 'room2', 'room0', 'office2', 'office3')


def archive(run, configs, history, historical_report, out):
    scenes = {}
    historical = json.loads(historical_report.read_text())
    for scene in SCENES:
        source = run / scene
        config_bytes = (configs / f'replica_{scene}.yaml').read_bytes()
        config = yaml.safe_load(config_bytes)
        payload = json.loads((source / 'results.json').read_text())
        if payload['config_sha256'] != sha256(config_bytes).hexdigest():
            raise ValueError(f'{scene}: different upstream evaluation config')
        track = payload['trajectory']
        data = config['data']
        sampled = list(range(data['training_start_index']*data['interval_selection'],
                             data['training_end_index']*data['interval_selection'],data['interval_selection']))
        queries = list(range(config['eval_start_idx'],config['eval_end_idx'],config['eval_step_size']))
        rows = payload['rows']
        if (payload['upstream_fit_frames'] != sampled or track['frames'] != sampled[1:] or
                [row['target_frame'] for row in rows] != queries):
            raise ValueError(f'{scene}: frames disagree with official cohort')
        reference = np.array(track['reference_c2w'])[:,:3,3]
        prediction = np.array(track['predicted_c2w'])[:,:3,3]
        errors, scale = sim3_errors(prediction,reference)
        ate = float(np.sqrt(np.mean(errors**2)))
        if not np.allclose(errors,track['errors_m'],rtol=0,atol=1e-10) or not np.isclose(scale,track['sim3_scale']):
            raise ValueError(f'{scene}: trajectory errors failed to reproduce')
        if not np.isclose(ate,track['ate_m'],rtol=0,atol=1e-10):
            raise ValueError(f'{scene}: ATE failed to reproduce')
        for mode,scores in payload['scores'].items():
            for metric, value in scores.items():
                if metric=='psnr_pooled':
                    continue
                if fmean(row[mode][metric] for row in rows)!=value:
                    raise ValueError(f'{scene}: {mode} {metric} failed to reproduce')
        result = dict(queries=len(queries),trajectory_frames=len(sampled)-1,
                      epf_ate_m=ate, epf_scores=payload['scores'],
                      epf_forward_render_seconds_median=median(row['forward_render_seconds'] for row in rows),
                      history=None)
        matched = historical['scenes'].get(scene)
        if matched:
            gt = history / 'results' / scene / 'global_BA' / 'gt_kitti.txt'
            digest = sha256(gt.read_bytes()).hexdigest()
            if matched['pose_sources'][gt.relative_to(history).as_posix()] != digest:
                raise ValueError(f'{scene}: source hash differs from historical check')
            gt_trajectory = np.loadtxt(gt).reshape(-1,3,4)[:,:,3]
            residuals, gt_scale = sim3_errors(gt_trajectory,reference)
            if residuals.max()>1e-6 or abs(gt_scale-1)>1e-6:
                raise ValueError(f'{scene}: historical targets do not match')
            result['history'] = dict(inceventgs_ate_m=matched['inceventgs_ate_m'],
                                     max_reference_residual_m=float(residuals.max()),
                                     archived_nvs=matched['archived_nvs'])
        scenes[scene] = result
        dest = out / scene
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/'results.json',dest/'results.json')
        for view in (queries[0],queries[len(queries)//2],queries[-1]):
            name = f'frame{view:06}.png'
            shutil.copyfile(source/name,dest/name)
    summary = dict(scenes=scenes,history_commit=historical['source_commit'],
                   scoring='49 official query indices per scene; EPF native grayscale, historical color metrics as archived',
                   mean_epf_ate_m=fmean(scene['epf_ate_m'] for scene in scenes.values()),
                   mean_epf_scores={mode:{metric:fmean(scene['epf_scores'][mode][metric] for scene in scenes.values())
                                         for metric in scenes[SCENES[0]]['epf_scores'][mode]}
                                    for mode in scenes[SCENES[0]]['epf_scores']})
    (out/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','configs','history','historical_report','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    archive(args.run,args.configs,args.history,args.historical_report,args.out)
