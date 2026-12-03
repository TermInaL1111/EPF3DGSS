"""Combine the original and independent IncEventGS cohorts by scene."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from summarize_inceventgs_benchmark import digest


def combine(inputs):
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
    groups = {}
    for dataset in ('dsec', 'eventscape'):
        members = [row for row in scenes.values() if row['dataset'] == dataset]
        if len(members) != 3:
            raise ValueError('The expanded benchmark requires three scenes in each domain')
        methods = {}
        for method in ('inceventgs', 'epf'):
            rows = [scene['methods'][method] for scene in members]
            methods[method] = dict(
                metrics={mode: {metric: fmean(row['metrics'][mode][metric] for row in rows)
                                for metric in fields}
                         for mode, fields in rows[0]['metrics'].items()},
                seconds=[row['seconds'] for row in rows],
                source_ate_m=[row['ate_m'] for row in rows])
        groups[dataset] = dict(scenes=len(members), targets=sum(row['query_count'] for row in members),
                               methods=methods)
    return dict(cohorts=cohorts, scenes=scenes, datasets=groups,
                aggregation='unweighted scene-level average, with four identical query frames per paired scene')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('original_cohort', 'original_report', 'added_cohort', 'added_report', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = combine(((args.original_cohort,args.original_report),(args.added_cohort,args.added_report)))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
