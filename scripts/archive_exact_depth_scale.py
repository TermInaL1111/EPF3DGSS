"""Replay and archive the two paired scale-gradient depth ablations."""

import argparse
from collections import defaultdict
import json
from math import exp
from pathlib import Path
from shutil import copy2, copytree
from statistics import fmean, median, quantiles
from tempfile import TemporaryDirectory

from summarize_metric_boundary_ablation import DEPTH_METRICS, NVS_METRICS, digest, load, summarize

PAIRS = {
    'weak': ('eventscape_metric_boundary_weak', 0.05),
    'strong': ('eventscape_metric_boundary', 0.20),
}
DOMAINS = ('dsec', 'eventscape', 'mvsec')


def depth_keys(data):
    return data['cap_m'], [(row['sequence'], row['index'], row['dvlt']['valid_pixels'])
                           for row in data['rows']]


def depth_distribution(reference, candidate):
    controls, updates = (report['rows'] for report in (reference, candidate))
    counts = {}
    for metric in ('absrel', 'unscaled_absrel'):
        paired = [(a['temporal_metric'][metric], b['temporal_metric'][metric])
                  for a, b in zip(controls, updates, strict=True)]
        previous, current = zip(*paired)
        scenes = defaultdict(list)
        for row, (old, new) in zip(controls, paired, strict=True):
            scenes[row['sequence']].append(new - old)
        counts[metric] = dict(
            windows=len(paired), improved=sum(new < old for old, new in paired),
            from_median=median(previous), to_median=median(current),
            from_p90=quantiles(previous, n=10, method='inclusive')[-1],
            to_p90=quantiles(current, n=10, method='inclusive')[-1],
            per_sequence_delta={scene: fmean(changes) for scene, changes in scenes.items()},
        )
    return counts


def differences(reference, candidate, metrics):
    return {name: candidate[name] - reference[name]
            for name in metrics if reference[name] is not None and candidate[name] is not None}


def mvsec_scale_shift(run):
    rows = load(run / 'mvsec_nvs.json')
    offsets = [value for row in rows for value in row['boundary_log_scale_offsets']['temporal_metric']]
    if len(offsets) != 2 * len(rows):
        raise ValueError('Expected one log-scale offset for each MVSEC source view')
    return dict(views=len(offsets), median_log_shift=median(offsets),
                median_multiplier=exp(median(offsets)),
                multiplier_range=[exp(min(offsets)), exp(max(offsets))])


def compare(runs, original, backups):
    pairs = {}
    for name, (previous, weight) in PAIRS.items():
        control = runs / previous
        experiment = runs / f'eventscape_metric_boundary_exact_{name}'
        configs = [load(folder / 'training/config.json') for folder in (control, experiment)]
        configs[0].setdefault('tile_weight', 0)
        if (configs[1].pop('exact_scale_gradient', False) is not True or configs[0] != configs[1]
                or configs[0]['metric_weight'] != weight or configs[0]['tile_weight'] != 0):
            raise ValueError(f'{name}: experiment differs beyond differentiation of the center')
        reports = []
        for folder in (control, experiment):
            sizes = summarize(folder, original, folder / 'training/latest.pt')
            if sizes != load(folder / 'comparison.json'):
                raise ValueError(f'{folder.name}: stored comparison differs from replay')
            reports.append(sizes)
        accepted = {}
        for filename in ('config.json', 'step_001000.pt', 'step_002000.pt'):
            accepted[filename] = digest(backups / name / filename)
            if accepted[filename] != digest(experiment / 'training' / filename):
                raise ValueError(f'{name}: weight or configuration backup differs from training: {filename}')
        if accepted['step_002000.pt'] != reports[1]['boundary_sha256']:
            raise ValueError(f'{name}: evaluation did not use final checkpoint')

        domains = {}
        for domain in DOMAINS:
            depth_data = [load(folder / f'{domain}_depth.json') for folder in (control, experiment)]
            if depth_keys(depth_data[0]) != depth_keys(depth_data[1]):
                raise ValueError(f'{name} {domain}: ground truth or depth cohort differs')
            baseline, updated = (report['results'][domain] for report in reports)
            old_depth, new_depth = (r['depth']['statistics']['temporal_metric'] for r in (baseline, updated))
            old_nvs, new_nvs = (r['nvs']['statistics'] for r in (baseline, updated))
            domains[domain] = dict(
                depth_delta=differences(old_depth, new_depth, DEPTH_METRICS),
                depth_distribution=depth_distribution(*depth_data),
                render_delta={arm: differences(old_nvs[arm], new_nvs[arm], NVS_METRICS)
                              for arm in ('boundary_temporal_metric', 'boundary_temporal_metric_meters')},
            )
        pairs[name] = dict(weight=weight, reference=reports[0], experiment=reports[1],
                           paired_deltas=domains, backup_sha256=accepted,
                           mvsec_depth_gauge=dict(reference=mvsec_scale_shift(control),
                                                 experiment=mvsec_scale_shift(experiment)))
    return pairs


def archive(runs, original, backups, destination):
    result = compare(runs, original, backups)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / destination.name
        stage.mkdir()
        for name in PAIRS:
            folder = stage / name
            run = runs / f'eventscape_metric_boundary_exact_{name}'
            folder.mkdir()
            for item in ('comparison.json', 'mvsec_nvs.json', 'mvsec_previews.json',
                         *(f'{domain}_depth.json' for domain in DOMAINS)):
                copy2(run / item, folder / item)
            for item in ('render_dsec_eventscape', 'previews'):
                copytree(run / item, folder / item)
            (folder / 'training').mkdir()
            for item in ('config.json', 'val.json'):
                copy2(run / 'training' / item, folder / 'training' / item)
        (stage / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('runs', 'original', 'backups', 'destination'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    archive(args.runs, args.original, args.backups, args.destination)
