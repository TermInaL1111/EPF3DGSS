"""Combine the original and independent IncEventGS cohorts by scene."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from summarize_inceventgs_benchmark import digest


def summarize_group(members):
    methods = {}
    for method in ('inceventgs', 'epf'):
        rows = [scene['methods'][method] for scene in members]
        methods[method] = dict(
            metrics={mode: {metric: fmean(row['metrics'][mode][metric] for row in rows)
                            for metric in fields}
                     for mode, fields in rows[0]['metrics'].items()},
            seconds=[row['seconds'] for row in rows],
            source_ate_m=[row['ate_m'] for row in rows])
    return dict(scenes=len(members), targets=sum(row['query_count'] for row in members), methods=methods)


def combine(inputs, sequence_holdout=False):
    scenes = {}
    cohorts = []
    for selection, results in inputs:
        lock = json.loads(selection.read_text())
        report = json.loads(results.read_text())
        expected = {entry['clip'] for entry in lock['cohorts']}
        if (report['locked_cohort_sha256'] != digest(selection) or report['missing']
                or report['scenes'].keys() != expected or scenes.keys() & expected):
            raise ValueError('Expected complete and disjoint evaluated scene cohorts')
        if any(scene['query_count'] != 4 or scene['fit_frame_count'] != 14
               for scene in report['scenes'].values()):
            raise ValueError('All scenes must use the original 14+4 frame protocol')
        scenes.update(report['scenes'])
        cohorts.append(dict(selection_sha256=digest(selection), results_sha256=digest(results),
                            scenes=sorted(expected)))
    groups, strict_groups = {}, {}
    for dataset, held_out in (('dsec', 'strict_holdout'), ('eventscape', 'town05_test')):
        members = [row for row in scenes.values() if row['dataset'] == dataset]
        if len(members) != 3:
            raise ValueError('The expanded benchmark requires three scenes in each domain')
        groups[dataset] = summarize_group(members)
        if sequence_holdout:
            strict = [row for row in members if row['split'] == held_out]
            if len(strict) != (1 if dataset == 'dsec' else 3):
                raise ValueError(f'Unexpected number of strictly held-out scenes in {dataset}')
            strict_groups[dataset] = summarize_group(strict)
    if sequence_holdout:
        return dict(cohorts=cohorts, strict_datasets=strict_groups,
                    scene_splits={name: row['split'] for name, row in scenes.items()},
                    aggregation='unweighted scene-level average on sequences outside training and validation')
    return dict(cohorts=cohorts, scenes=scenes, datasets=groups,
                aggregation='unweighted scene-level average, with four identical query frames per paired scene')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('original_cohort', 'original_report', 'added_cohort', 'added_report', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--sequence-holdout', action='store_true')
    args = parser.parse_args()
    inputs = ((args.original_cohort, args.original_report), (args.added_cohort, args.added_report))
    result = combine(inputs, sequence_holdout=args.sequence_holdout)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
