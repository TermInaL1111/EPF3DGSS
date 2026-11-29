"""Recompute the main rendering and geometry summaries from shipped archives."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import fmean

from audit_nvs_protocol import audit
from summarize_attribute_supervision import read_json
from summarize_dsec_wide_nvs import summarize as summarize_wide
from summarize_source_view_supervision import index, summarize as summarize_training
from verify_external_nvs import pixel_center_comparison, verify as verify_external


def check_scores(rows, scores, common_normal_rows=None):
    for metric, expected in scores.items():
        selected = common_normal_rows if metric == 'cloud_normal_consistency' else rows
        actual = fmean(row[metric] for row in selected)
        if not isclose(actual, expected, rel_tol=0., abs_tol=1e-12):
            raise ValueError(f'{metric} archive mean {actual} differs from {expected}')


def check_geometry(results):
    archive = results / 'monocular_geometry'
    final = read_json(results / 'monocular_geometry_final.json')
    for dataset, key in (('dsec', 'scores'), ('eventscape', 'summary')):
        report = read_json(archive / f'{dataset}_18frame.json')
        rows = report['rows']
        if len(index(rows, 'sequence', 'start')) != final[dataset]['windows']:
            raise ValueError(f'{dataset} geometry clip count differs')
        if report[key] != final[dataset][key]:
            raise ValueError(f'{dataset} geometry summary differs')
        normals = [row for row in rows if all(row[arm].get('cloud_normal_consistency') is not None
                                            for arm in report[key])]
        for arm, scores in report[key].items():
            check_scores([row[arm] for row in rows], scores, [row[arm] for row in normals])

    nov28 = read_json(results / 'nov28_completed.json')
    depth = read_json(results / 'eventscape_distillation_final.json')
    depth_windows = None
    for arm in ('direct', 'saag', 'realm'):
        report = read_json(archive / f'eventscape_depth_{arm}.json')
        rows = report['rows']
        windows = index(rows, 'sequence', 'start')
        if len(windows) != depth['windows'] or (depth_windows and windows != depth_windows):
            raise ValueError(f'EventScape {arm} depth windows differ')
        depth_windows = windows
        check_scores([row['student'] for row in rows], depth['scores'][arm])
        check_scores([row['teacher'] for row in rows], depth['scores']['teacher'])

    mvsec = results / 'mvsec_outdoor_night1'
    report = read_json(mvsec / 'comparison.json')
    if report != nov28['mvsec_outdoor']:
        raise ValueError('MVSEC night1 geometry summary differs')
    scores = {}
    for arm in ('teacher', 'base', 'adapted'):
        rows = read_json(mvsec / f'{arm}.json')['rows']
        if len(index(rows, 'flight', 'start')) != report['windows']:
            raise ValueError(f'MVSEC {arm} geometry clip count differs')
        scores[arm] = {(row['flight'], row['start']): row for row in rows}
    reference = scores['teacher']
    if any(rows.keys() != reference.keys() or any(
            row['frames'] != reference[key]['frames'] for key, row in rows.items())
           for rows in scores.values()):
        raise ValueError('MVSEC geometry arms used different frames')
    normals = [key for key in reference if all(rows[key].get('cloud_normal_consistency') is not None
                                               for rows in scores.values())]
    for arm, rows in scores.items():
        check_scores(rows.values(), report['scores'][arm], [rows[key] for key in normals])


def main(results):
    archive = results / 'source_view_supervision'
    reference = archive / 'evggs_mvsec_aligned.json'
    for filename, rgb_teacher in (('comparison.json', False), ('rgb_teacher_comparison.json', True)):
        actual = summarize_training(archive, 12000, reference, rgb_teacher=rgb_teacher, archived=True)
        frozen = read_json(archive / filename)
        expected = {key: value for key, value in frozen.items() if key not in ('initial_checkpoint', 'checkpoints')}
        if json.loads(json.dumps(actual)) != expected:
            raise ValueError(f'Paired continuation archive differs from {filename}')
    if audit(results) != read_json(results / 'nvs_protocol_audit.json'):
        raise ValueError('NVS split and sampling audit differs')
    list(verify_external(results))
    if pixel_center_comparison(results) != read_json(results / 'external_nvs' / 'pixel_center_comparison.json'):
        raise ValueError('Short-window raster projection comparison differs')
    wide = results / 'dsec_wide_nvs'
    if json.loads(json.dumps(summarize_wide(wide, ['epf.json', 'evggs.json']))) != read_json(wide / 'comparison.json'):
        raise ValueError('DSEC wide-view summary differs')
    check_geometry(results)
    print('Verified paired training schedules, rendering summaries, and archived geometry metrics.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    main(parser.parse_args().results)
