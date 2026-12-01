"""Prepare verified Draftpaper bindings for frozen-head controls and shared TUM-VIE poses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_visibility_evidence import write_verified
from review_inceventgs_archive import review
from summarize_nvs_geometry_controls import summarize


def binding(artifact, digest, locator, dataset, protocol, arm, metric, value, count):
    scope = f'{dataset}_{protocol}_{arm}'
    return dict(entity_role=f'result_metric_{metric}', value=value,
                unit={'ate_m': 'm', 'psnr': 'dB'}.get(metric, 'unitless'),
                evidence_role='supporting', cohort_id=dataset, cohort_view_id=scope,
                estimand_id=f'{scope}_{metric}', analysis_spec_id=f'{dataset}_{protocol}',
                sample_unit='trajectory' if metric == 'ate_m' else 'target',
                split_id='cross_domain_test' if dataset in ('mvsec', 'tumvie') else 'held_out',
                run_id=scope, model_id=arm, metric_dimension=metric,
                aggregation=f'position RMSE over {count} frames' if metric == 'ate_m' else f'mean over {count} matched views',
                analysis_variant=protocol, confidence='verified', source_artifact=artifact,
                source_hash=digest, source_locator=locator)


def prepare(repo, archive, project):
    controls = repo / 'results/nvs_geometry_controls'
    archived = repo / 'results/inceventgs_local/archived_comparison.json'
    sources = (
        (controls / 'comparison.json', 'frozen_head_geometry_controls.json',
         summarize(controls, repo / 'results/dsec_wide_nvs', repo / 'results/visibility_fusion/test_visibility/mvsec.json')),
        (archived, 'inceventgs_archived_comparison.json',
         review(archive, repo / 'results/tumvie/five_sequences')),
    )
    rows = []
    for path, filename, verified in sources:
        payload = path.read_bytes()
        if json.loads(payload) != verified:
            raise ValueError(f'Recomputing {path} changed the archived results')
        artifact = f'results/evidence/{filename}'
        digest = sha256(payload).hexdigest()
        write_verified(project / artifact, payload)
        if path == archived:
            for scene, results in verified['scenes'].items():
                if not scene.startswith('mocap-'):
                    continue
                for arm in ('inceventgs', 'epf'):
                    key = f'{arm}_ate_m'
                    rows.append(binding(artifact, digest, f'/scenes/{scene}/{key}', 'tumvie',
                                        f'{scene}_matched39', arm, 'ate_m', results[key], results['frames_scored']))
            continue
        for dataset, groups in verified.items():
            if dataset == 'weights_sha256':
                continue
            for group, results in groups.items():
                if dataset == 'mvsec' and group != 'all':
                    continue
                metrics = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex') if group == 'all' else ('psnr',)
                for arm, result in results['arms'].items():
                    for metric in metrics:
                        locator = f'/{dataset}/{group}/arms/{arm}/scores/{metric}'
                        rows.append(binding(artifact, digest, locator, dataset, f'fixed_head_{group}',
                                            arm, metric, result['scores'][metric], results['windows']))
    output = project / 'results/evidence/geometry_controls_bindings.json'
    write_verified(output, (json.dumps({'bindings': rows}, indent=2, allow_nan=False) + '\n').encode())
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'archive', 'project'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.repo, args.archive, args.project)
