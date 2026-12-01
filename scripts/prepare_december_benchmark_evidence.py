"""Prepare the verified Replica, paired IncEventGS, and DSEC pose-chain evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from prepare_visibility_evidence import write_verified


def evidence(artifact, digest, locator, value, cohort, model, metric, unit, group, size, sample):
    scope = f'{cohort}_{group}_{model}'
    return dict(entity_role=f'result_metric_{metric}', value=value, unit=unit, evidence_role='supporting',
                cohort_id=cohort, cohort_view_id=scope, estimand_id=f'{scope}_{metric}',
                analysis_spec_id=f'{cohort}_{group}', sample_unit=sample, split_id=group,
                run_id=scope, model_id=model, metric_dimension=metric,
                aggregation=f'{size} {sample} samples under {group}',
                analysis_variant=group, confidence='verified', source_artifact=artifact,
                source_hash=digest, source_locator=locator)


def prepare(repo, project):
    rows = []

    def source(path, filename):
        payload = path.read_bytes()
        artifact = f'results/evidence/{filename}'
        write_verified(project / artifact, payload)
        return json.loads(payload), artifact, sha256(payload).hexdigest()

    replica, artifact, digest = source(repo/'results/replica_epf/comparison.json','replica_epf_five_scenes.json')
    for scene, values in replica['scenes'].items():
        cohort = f'replica_{scene}'
        raw = json.loads((repo/f'results/replica_epf/{scene}/results.json').read_text())
        if len(raw['rows'])!=values['queries'] or len(raw['trajectory']['frames'])!=values['trajectory_frames']:
            raise ValueError(f'{scene}: invalid archived cohort')
        if abs(values['epf_ate_m']-fmean(error**2 for error in raw['trajectory']['errors_m'])**.5)>1e-10:
            raise ValueError(f'{scene}: trajectory results diverged')
        for mode, metrics in values['epf_scores'].items():
            for metric, value in metrics.items():
                if metric=='psnr_pooled':
                    continue
                if value!=fmean(row[mode][metric] for row in raw['rows']):
                    raise ValueError(f'{scene}: {mode}/{metric} differs from the per-target values')
                rows.append(evidence(artifact,digest,f'/scenes/{scene}/epf_scores/{mode}/{metric}',value,
                                     cohort,'epf',metric,'dB' if metric=='psnr' else 'unitless',mode,
                                     values['queries'],'target'))
        for method, key, owner in (('epf','epf_ate_m',values),('inceventgs','inceventgs_ate_m',values['history'])):
            if owner is None:
                continue
            prefix = f'/scenes/{scene}' if method=='epf' else f'/scenes/{scene}/history'
            rows.append(evidence(artifact,digest,f'{prefix}/{key}',owner[key],cohort,method,
                                 'ate_m','m','official_trajectory',values['trajectory_frames'],'frame'))

    paired, artifact, digest = source(repo/'results/inceventgs_local/eventscape_holdout14/paired.json',
                                      'eventscape_inceventgs_holdout14.json')
    expected = paired['float_renders']['sha256']
    archive = repo/'results/inceventgs_local/eventscape_holdout14/paired.npz'
    if sha256(archive.read_bytes()).hexdigest()!=expected:
        raise ValueError('Paired EventScape float render archive changed')
    for model, result in paired['metrics'].items():
        for mode, values in result['metrics'].items():
            for metric, value in values.items():
                if metric!='psnr_pooled' and abs(value-fmean(r['scores'][model][mode][metric]
                                                            for r in paired['results']))>1e-10:
                    raise ValueError(f'EventScape {model} {mode} {metric} differs from the per-target values')
                rows.append(evidence(artifact,digest,f'/metrics/{model}/metrics/{mode}/{metric}',value,
                                     'eventscape_town05_seq0',model,metric,'dB' if metric.startswith('psnr') else 'unitless',
                                     f'holdout14_{mode}',len(paired['results']),'target'))

    chain = repo/'results/dsec_pose_chain'
    for split,path in (('validation',chain/'nvs_validation.json'),
                       ('strict_holdout',chain/'strict_holdout/nvs_strict.json')):
        details = json.loads(path.read_text())
        targets = details['results']
        if any(row['target'] in row['pose_chain']['input_frames'] for row in targets):
            raise ValueError('An NVS target was used as input to pose estimation')
        summary = {}
        for arm in targets[0]['scores']:
            summary[arm] = {metric:fmean(row['scores'][arm][metric] for row in targets)
                      for metric in ('psnr','ssim','lpips_vgg','lpips_alex')}
        filename = f'dsec_pose_chain_{split}_scores.json'
        artifact = f'results/evidence/{filename}'
        payload = (json.dumps(summary,indent=2,allow_nan=False)+'\n').encode()
        write_verified(project/ artifact,payload)
        digest = sha256(payload).hexdigest()
        for model, scores in summary.items():
            for metric,value in scores.items():
                rows.append(evidence(artifact,digest,f'/{model}/{metric}',value,'dsec_pose_chain',model,metric,
                                     'dB' if metric=='psnr' else 'unitless',split,len(targets),'target'))
    output = project/'results/evidence/december_benchmark_bindings.json'
    write_verified(output,(json.dumps({'bindings':rows},indent=2,allow_nan=False)+'\n').encode())
    print(output)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo','project'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    prepare(args.repo,args.project)
