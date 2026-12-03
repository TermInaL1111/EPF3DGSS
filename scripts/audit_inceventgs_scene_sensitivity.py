"""Recompute paired scene differences and their sensitivity to scene choice."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from summarize_inceventgs_benchmark import digest


CLIPS = {
    'dsec_thun_00_a_2': 'dsec_thun_00_a_2_holdout14',
    'dsec_zurich_01_a_2': 'dsec_zurich_01_a_2_holdout14',
    'dsec_zurich_01_b_2': 'independent_1203/dsec_zurich_01_b_2',
    'eventscape_town05_seq0_0': 'eventscape_holdout14',
    'eventscape_town05_seq1_0': 'eventscape_town05_seq1_0_holdout14',
    'eventscape_town05_seq105_0': 'independent_1203/eventscape_town05_seq105_0',
}


def metric_deltas(epf, inc):
    return {mode: {metric: value - inc[mode][metric] for metric, value in fields.items()}
            for mode, fields in epf.items()}


def leave_one_out(records):
    report = {}
    for mode, fields in next(iter(records.values())).items():
        report[mode] = {}
        for metric in fields:
            values = {scene: value[mode][metric] for scene, value in records.items()}
            remaining = {omitted: fmean(value for scene, value in values.items() if scene != omitted)
                         for omitted in values}
            report[mode][metric] = dict(mean=fmean(values.values()), leave_one_scene_out=remaining,
                                        leave_one_scene_out_range=[min(remaining.values()), max(remaining.values())])
    return report


def audit(root, cpu_replay=False):
    archive = root / 'benchmark_six_scenes_1203.json'
    benchmark = json.loads(archive.read_bytes())
    if benchmark['scenes'].keys() != CLIPS.keys():
        raise ValueError('Expected the locked six-scene cohort')
    domains = defaultdict(dict)
    scenes = {}
    for clip, folder in CLIPS.items():
        report_path = root / folder / 'paired.json'
        report = json.loads(report_path.read_bytes())
        archived = benchmark['scenes'][clip]
        payload_hash = digest(report_path.with_suffix('.npz'))
        frames = [row['frame_id'] for row in report['results']]
        if (report['dataset'] != archived['dataset'] or report['sequence'] != archived['sequence']
                or len(report['fit_frames']) != 14 or len(frames) != 4 or len(set(frames)) != 4
                or max(report['fit_frames']) >= min(frames)
                or payload_hash != report['float_renders']['sha256']):
            raise ValueError(f'{clip}: fitting, query or render artifact changed')
        methods = report['metrics']
        for name in ('epf', 'inceventgs'):
            metrics = methods[name]['metrics']
            if (metrics != archived['methods'][name]['metrics']
                    or methods[name]['seconds'] != archived['methods'][name]['seconds']):
                raise ValueError(f'{clip}/{name}: raw report and summary disagree')
            for mode, fields in metrics.items():
                for metric, value in fields.items():
                    if metric == 'psnr_pooled':
                        continue
                    scores = [row['scores'][name][mode][metric] for row in report['results']]
                    if abs(fmean(scores) - value) > 1e-9:
                        raise ValueError(f'{clip}/{name} {mode} {metric}: per-query mean changed')
        deltas = metric_deltas(methods['epf']['metrics'], methods['inceventgs']['metrics'])
        if archived['sequence'] == 'thun_00_a':
            split = 'strict_thun'
        else:
            split = archived['dataset']
        domains[archived['dataset']][clip] = deltas
        scenes[clip] = dict(dataset=archived['dataset'], split=split, queries=frames,
                            paired_delta_epf_minus_inc=deltas,
                            seconds={name: method['seconds'] for name, method in methods.items()},
                            report_sha256=digest(report_path), render_sha256=payload_hash)
        if cpu_replay:
            from recompute_inceventgs_pair import recompute

            scenes[clip]['cpu_replay_metrics'] = recompute(report_path, report_path.with_suffix('.npz'))
    groups = {name: leave_one_out(records) for name, records in domains.items()}
    for domain, fields in groups.items():
        means = benchmark['datasets'][domain]['methods']
        expected = metric_deltas(means['epf']['metrics'], means['inceventgs']['metrics'])
        if any(abs(row['mean'] - expected[mode][metric]) > 1e-9
               for mode, metric_rows in fields.items() for metric, row in metric_rows.items()):
            raise ValueError(f'{domain}: the scene-level aggregate changed')
    return dict(cohort_sha256=digest(archive), scene_metrics=scenes, groups=groups,
                statistic='equal scene weights, omit one paired scene at a time')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpu-replay', action='store_true', help='Recompute each view from its float render')
    args = parser.parse_args()
    report = audit(args.root, args.cpu_replay)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
