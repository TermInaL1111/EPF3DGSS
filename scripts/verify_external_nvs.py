"""Recompute the paired EvGGS/EPF table from the archived per-window scores."""

import argparse
import csv
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from summarize_attribute_supervision import manifest_windows, read_json
from summarize_multiscene_gaussians import METRICS
from summarize_source_view_supervision import index


def verify(results):
    external = results / 'external_nvs'
    archive = results / 'source_view_supervision'
    summary = read_json(external / 'comparison.json')
    protocol = summary['protocol']
    reference = read_json(archive / 'evggs_mvsec_aligned.json')
    run = next(row for row in read_json(results / 'run_manifest.json')['runs']
               if row['id'] == 'source_view_rgb_teacher_12000')
    if (protocol['epf_checkpoint_sha256'] != run['checkpoint_sha256']
            or protocol['source_offsets'] != [0, 2] or protocol['target_offset'] != run['target']):
        raise ValueError('EPF checkpoint or temporal protocol differs from the run manifest')

    cameras = archive / 'camera_manifests'
    config = dict(dsec_temporal_cameras=cameras / 'dsec_temporal_cameras',
                  eventscape_cameras=cameras / 'eventscape_rgbd_cameras')

    for dataset, camera_key in (('dsec', 'dsec_temporal_cameras'), ('eventscape', 'eventscape_cameras')):
        camera_dir = config[camera_key]
        recorded = summary[dataset]
        baseline = read_json(external / f'evggs_{dataset}.json')
        if (baseline['dataset'], baseline['split'], baseline['native']) != (dataset, 'test', False):
            raise ValueError(f'Unexpected EvGGS evaluation protocol for {dataset}')
        for key in ('upstream_commit', 'weights', 'sha256', 'weights_step'):
            if baseline[key] != reference[key]:
                raise ValueError(f'{dataset} EvGGS {key} differs from the official-weight record')

        evggs = baseline['results']
        epf = read_json(external / f'epf_calibrated_{dataset}.json')
        expected = manifest_windows(config, dataset, 'test')
        for rows in (evggs, epf):
            if index(rows, 'sequence', 'frame') != expected:
                raise ValueError(f'{dataset} scores do not match the archived test windows')
        if (recorded['windows'] != len(expected)
                or recorded['scenes'] != len({sequence for sequence, _ in expected})
                or recorded['test_manifest_sha256'] != sha256((camera_dir / 'test.json').read_bytes()).hexdigest()):
            raise ValueError(f'{dataset} comparison does not match the camera manifest')
        for row in evggs:
            frame = row['frame']
            if row['sources'] != [frame, frame + 2] or row['target'] != frame + 4:
                raise ValueError(f'Unexpected offsets for {row["sequence"]}:{frame}')

        means = {}
        for model, rows in (('evggs', evggs), ('epf', epf)):
            metrics = {}
            for metric in METRICS:
                values = [row['matched'][metric] for row in rows]
                if not all(map(isfinite, values)):
                    raise ValueError(f'{dataset}/{model}/{metric} contains nonfinite values')
                metrics[metric] = mean(values)
                if not isclose(metrics[metric], recorded[model][metric], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f'{dataset}/{model}/{metric} does not match the archived mean')
            means[model] = metrics
            yield dict(dataset=dataset, model=model, windows=len(expected), **metrics)
        for metric, direction in METRICS.items():
            margin = direction * (means['epf'][metric] - means['evggs'][metric])
            if not isclose(margin, recorded['epf_advantage'][metric], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f'{dataset}/{metric} does not match the archived difference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--csv', type=Path, help='Write the verified result table')
    args = parser.parse_args()
    table = list(verify(args.results))
    if args.csv:
        with args.csv.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f'Verified {len(table)} rows and {sum(row["windows"] for row in table if row["model"] == "evggs")} paired windows.')
