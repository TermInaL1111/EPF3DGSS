"""Prepare Draftpaper evidence for the verified visibility-fusion archive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from summarize_visibility_fusion import METRICS, held_out, read_json, select


def evidence_rows(report, artifact, digest):
    rows = []
    for split, datasets in (('validation', report['selection']['validation']), ('test', report['test'])):
        for dataset, results in datasets.items():
            for arm, conditions in results['means'].items():
                for condition, values in conditions.items():
                    camera = 'reference_pose' if condition.endswith('_calibrated') else 'predicted_pose'
                    scope = f'{dataset}_{split}_{arm}_{condition}'
                    path = '/selection/validation' if split == 'validation' else '/test'
                    for metric in METRICS:
                        rows.append(dict(
                            entity_role=f'result_metric_{metric}', value=values[metric],
                            unit='dB' if metric == 'psnr' else 'unitless',
                            evidence_role='supporting', cohort_id=dataset, cohort_view_id=scope,
                            estimand_id=f'{scope}_{metric}', analysis_spec_id=f'visibility_fusion_{camera}',
                            sample_unit='window', split_id='cross_domain_test' if dataset == 'mvsec' else split,
                            run_id=f'visibility_fusion_{arm}_12000', model_id=arm, metric_dimension=metric,
                            aggregation=f"mean over {results['windows']} paired windows",
                            analysis_variant=condition, confidence='verified',
                            source_artifact=artifact, source_hash=digest,
                            source_locator=f'{path}/{dataset}/means/{arm}/{condition}/{metric}',
                        ))
    return rows


def write_verified(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f'Existing evidence differs: {path}')
        return
    with path.open('xb') as stream:
        stream.write(payload)


def prepare(archive, cameras, project):
    source = archive / 'comparison.json'
    report = read_json(source)
    selection = select(archive, cameras)
    if selection != read_json(archive / 'selection.json') or held_out(archive, selection, cameras) != report:
        raise ValueError('Archived visibility results did not reproduce')
    payload = source.read_bytes()
    artifact = 'results/evidence/visibility_fusion.json'
    write_verified(project / artifact, payload)
    output = project / 'results/evidence/visibility_fusion_bindings.json'
    rows = evidence_rows(report, artifact, sha256(payload).hexdigest())
    write_verified(output, (json.dumps({'bindings': rows}, indent=2, allow_nan=False) + '\n').encode())
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'cameras', 'project'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.cameras, args.project)
