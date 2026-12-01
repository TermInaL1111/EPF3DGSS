"""Verify and bind the two reported DSEC metric-readout comparison tables."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_visibility_evidence import write_verified
from summarize_dsec_metric_readout import summarize


def evidence_row(verified, experiment, group, section, arm, metric, artifact, digest):
    data = verified['results'][group]
    scope = f'dsec_readout_{experiment}_{group}_{arm}'
    if section == 'geometry':
        sample_unit, size = 'source_pair', data['source_pairs']
    else:
        sample_unit, size = 'target', data['targets']
    units = dict(psnr='dB', translation_error_m='m', displacement_absolute_error_m='m',
                 translation_direction_error_deg='deg')
    return dict(entity_role=f'result_metric_{metric}', value=data[section][arm][metric],
                unit=units.get(metric, 'unitless'), evidence_role='supporting', cohort_id='dsec',
                cohort_view_id=scope, estimand_id=f'{scope}_{metric}',
                analysis_spec_id=f'dsec_readout_{experiment}_{group}', sample_unit=sample_unit,
                split_id='validation' if experiment=='direction_validation' else group,
                run_id=scope, model_id=arm, metric_dimension=metric,
                aggregation=f'mean over {size} distinct {sample_unit}s', analysis_variant=experiment,
                confidence='verified', source_artifact=artifact, source_hash=digest,
                source_locator=f'/results/{group}/{section}/{arm}/{metric}')


def prepare(root, project):
    rows = []
    configurations = (
        ('pilot', ('epf_predicted','epf_metric_scale_both','epf_metric_constant_both','epf_metric_conditioned_both'),
         ('displacement_absolute_error_m','translation_error_m','point_absrel','unscaled_absrel'),
         ('all','extrapolation','strict_holdout')),
        ('direction_validation', ('epf_predicted','epf_direction_anchor_speed','epf_direction_adaptive_speed'),
         ('translation_direction_error_deg','translation_error_m','point_absrel','unscaled_absrel','pose_auc20'),
         ('all','extrapolation')),
    )
    for experiment, arms, geometry_metrics, groups in configurations:
        run = root / experiment
        summary = summarize(run, direction=experiment=='direction_validation')
        payload = (run/'comparison.json').read_bytes()
        if json.loads(payload)!=summary:
            raise ValueError(f'Independent summary differs for {experiment}')
        file = f'results/evidence/dsec_metric_{experiment}.json'
        write_verified(project/file,payload)
        digest = sha256(payload).hexdigest()
        for arm in arms:
            for metric in geometry_metrics:
                rows.append(evidence_row(summary,experiment,'all','geometry',arm,metric,file,digest))
            for group in groups:
                for metric in (('psnr','ssim','lpips_vgg','lpips_alex') if group=='all' else ('psnr',)):
                    rows.append(evidence_row(summary,experiment,group,'nvs',arm,metric,file,digest))
    filename = project/'results/evidence/dsec_metric_readout_bindings.json'
    write_verified(filename,(json.dumps({'bindings':rows},indent=2,allow_nan=False)+'\n').encode())
    return filename


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('project',type=Path)
    args = parser.parse_args()
    print(prepare(args.archive,args.project))
