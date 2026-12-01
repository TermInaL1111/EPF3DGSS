"""Prepare Draftpaper bindings for the paired DSEC geometry and TUM-VIE ATE."""

import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean

from prepare_visibility_evidence import write_verified


def prepare(repo, project):
    dsec = repo/'results/monocular_geometry/dsec_18frame_teacher_summary.json'
    report = repo/'results/monocular_geometry/dsec_18frame_teacher.json'
    tum = repo/'results/tumvie/mocap_desk2_epf_trajectory.json'
    summary = json.loads(dsec.read_text())
    trajectory = json.loads(tum.read_text())
    if summary['report_sha256']!=sha256(report.read_bytes()).hexdigest() or summary['windows']!=207:
        raise ValueError('DSEC paired archive does not match its verified report')
    if trajectory['frames']!=list(range(50,90)) or not isclose(
            sqrt(fmean(error**2 for error in trajectory['errors_m'])),trajectory['ate_m'],rel_tol=1e-12):
        raise ValueError('TUM-VIE desk2 trajectory and ATE disagree')
    rows = []
    for source in (dsec,tum):
        payload = source.read_bytes()
        artifact = f'results/evidence/{source.name}'
        digest = sha256(payload).hexdigest()
        write_verified(project/artifact,payload)
        if source==dsec:
            analysis = 'dsec_teacher_student_207_same_support'
            cohort, split = 'dsec','held_out'
            cohort_size = '207 windows'
            values = [(arm,metric,value,f'/scores/{arm}/{metric}') for arm,scores in summary['scores'].items()
                      for metric,value in scores.items()]
        else:
            analysis = 'tumvie_mocap_desk2_stitched_single_sim3'
            cohort, split = 'tumvie','cross_domain_test'
            cohort_size = 'one 40-frame trajectory'
            values = [('epf_eventscape_realm','ate_m',trajectory['ate_m'],'/ate_m')]
        for arm,metric,value,locator in values:
            scope = f'{analysis}_{arm}'
            rows.append(dict(entity_role=f'result_metric_{metric}',value=value,
                             unit='m' if metric=='ate_m' else 'unitless',evidence_role='supporting',
                             cohort_id=cohort,cohort_view_id=scope,estimand_id=f'{scope}_{metric}',
                             analysis_spec_id=analysis,sample_unit='window' if source==dsec else 'trajectory',
                             split_id=split,run_id=scope,model_id=arm,metric_dimension=metric,
                             aggregation=f'mean over {cohort_size}' if source==dsec else 'position RMSE over 40 frames',
                             analysis_variant='paired_geometry' if source==dsec else 'sim3_aligned',
                             confidence='verified',source_artifact=artifact,source_hash=digest,source_locator=locator))
    path = project/'results/evidence/december_geometry_bindings.json'
    write_verified(path,(json.dumps({'bindings':rows},indent=2,allow_nan=False)+'\n').encode())
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('project',type=Path)
    args = parser.parse_args()
    prepare(args.repo,args.project)
