"""Stage verified MVSEC color and Replica reproduction evidence for review."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from archive_inceventgs_replica import SCENES, archive_scene
from archive_mvsec_color_adaptation import verify
from prepare_visibility_evidence import write_verified


IMAGE_UNITS = {'psnr': 'dB', 'ssim': 'unitless', 'lpips_vgg': 'unitless', 'lpips_alex': 'unitless'}


def binding(source, protocol, dataset, arm, condition, metric, value, locator, count):
    scope = f'{protocol}_{arm}_{condition}'
    return dict(entity_role=f'result_metric_{metric}', value=value,
                unit=IMAGE_UNITS.get(metric, 'm'), evidence_role='supporting',
                cohort_id=dataset, cohort_view_id=scope, estimand_id=f'{scope}_{metric}',
                analysis_spec_id=protocol, sample_unit='trajectory' if metric == 'ate_m' else 'target',
                split_id='held_out', run_id=scope, model_id=arm, metric_dimension=metric,
                aggregation=f'position RMSE over {count} frames' if metric == 'ate_m'
                else f'mean over {count} paired targets',
                analysis_variant=condition, confidence='verified', source_locator=locator, **source)


def register_source(file, evidence, name, expected):
    payload = file.read_bytes()
    if json.loads(payload) != json.loads(json.dumps(expected)):
        raise ValueError(f'{file}: independent replay changed the result')
    write_verified(evidence / name, payload)
    return dict(source_artifact=f'results/evidence/{name}', source_hash=sha256(payload).hexdigest())


def prepare(repo, runs, project):
    results = repo / 'results'
    evidence = project / 'results/evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    reference = results / 'nvs_geometry_controls/mvsec.json'
    mvsec = verify(runs / 'mvsec_color_adaptation_20261202', reference,
                   runs / 'weight_backups/2026-12-02_mvsec_color')
    source = register_source(results / 'mvsec_color_adaptation/comparison.json', evidence,
                             'mvsec_color_adaptation.json', mvsec)
    rows = []
    for arm, modes in mvsec['heldout']['means'].items():
        for condition, metrics in modes.items():
            for metric in IMAGE_UNITS:
                rows.append(binding(source, 'mvsec_color_adaptation_72', 'mvsec', arm,
                                    condition, metric, metrics[metric],
                                    f'/heldout/means/{arm}/{condition}/{metric}', 72))

    archive = results / 'inceventgs_local/replica_official'
    live = runs / 'inceventgs/replica_official'
    replica = {scene: archive_scene(live / scene, archive / scene, results / 'replica_epf' / scene / 'results.json')
               for scene in SCENES}
    source = register_source(archive / 'comparison.json', evidence, 'replica_official_three_scene.json', replica)
    for scene, report in replica.items():
        for arm in ('inceventgs', 'epf'):
            protocol = f'replica_{scene}_official_reproduction'
            row = report[arm]
            for condition, metrics in row['scores'].items():
                for metric in IMAGE_UNITS:
                    rows.append(binding(source, protocol, 'replica', arm, condition, metric,
                                        metrics[metric], f'/{scene}/{arm}/scores/{condition}/{metric}', report['queries']))
            rows.append(binding(source, protocol, 'replica', arm, 'sim3_aligned', 'ate_m',
                                row['ate_m'], f'/{scene}/{arm}/ate_m', report['queries']))
    output = evidence / 'mvsec_replica_bindings.json'
    write_verified(output, (json.dumps({'bindings': rows}, indent=2, allow_nan=False) + '\n').encode())
    print(f'{len(rows)} verified candidate bindings in {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'runs', 'project'):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
