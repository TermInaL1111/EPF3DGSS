"""Verify selected pixel-head renders against the locked IncEventGS prefix and queries."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import ROOT, digest, read
from audit_nvs_pixel_attributes import WORK


CLIPS = ('dsec_thun_00_a_2', 'eventscape_town05_seq0_0', 'eventscape_town05_seq1_0')
KEYS = ('dataset', 'sequence', 'fit_frames', 'input_intervals', 'fit_event_sha256', 'fit_event_count',
        'inc_config_sha256', 'inc_checkpoint_sha256', 'query_intrinsics', 'query_image_size')


def summarize(work):
    gate = read(work/'validation_audit.json')
    assert gate['selected']
    scenes = {}
    for name in CLIPS:
        baseline = read(ROOT/'pairs504'/f'{name}.json')
        current = {arm: read(work/'inceventgs_pair_holdout'/arm/f'{name}.json') for arm in ('control', 'pixel')}
        source = Path(baseline['float_renders']['path'])
        assert digest(source) == baseline['float_renders']['sha256']
        with np.load(source, allow_pickle=False) as original:
            for arm, report in current.items():
                assert report['epf_weights_sha256'] == gate[arm]['sha256']
                assert all(report[k] == baseline[k] for k in KEYS)
                payload = Path(report['float_renders']['path'])
                assert digest(payload) == report['float_renders']['sha256']
                with np.load(payload, allow_pickle=False) as raw:
                    assert np.array_equal(original['target'], raw['target'])
                assert len(report['results']) == len(baseline['results']) == 4
                for row, reference in zip(report['results'], baseline['results'], strict=True):
                    assert all(row[k] == reference[k] for k in ('frame_id', 'relative_time_seconds', 'query_c2w'))
                    assert row['scores']['epf_zero']['query_in_model_frame'] == row['scores']['epf']['query_in_model_frame']
                    for mode in ('direct', 'log_affine'):
                        assert all(abs(value-reference['scores']['inceventgs'][mode][metric]) < .0002
                                   for metric, value in row['scores']['inceventgs'][mode].items())
        for field in ('source_pose_prediction', 'source_scale', 'ate_m'):
            assert np.allclose(current['control']['metrics']['epf'][field], current['pixel']['metrics']['epf'][field],
                               rtol=1e-5, atol=1e-5)
        methods = {'IncEventGS': baseline['metrics']['inceventgs'],
                   '504 starter': baseline['metrics']['epf'], '504 starter zero': baseline['metrics']['epf_zero']}
        for arm, report in current.items():
            methods.update({arm: report['metrics']['epf'], f'{arm} zero': report['metrics']['epf_zero']})
        scenes[name] = {k: baseline[k] for k in KEYS}
        scenes[name]['target_frames'] = [row['frame_id'] for row in baseline['results']]
        scenes[name]['methods'] = {label: {k: method[k] for k in ('metrics', 'seconds', 'brightness', 'ate_m')}
                                   for label, method in methods.items()}
    domains = {}
    for domain in ('dsec', 'eventscape'):
        records = [row['methods'] for row in scenes.values() if row['dataset'] == domain]
        domains[domain] = {
            mode: {method: {metric: fmean(row[method]['metrics'][mode][metric] for row in records)
                            for metric in group['metrics'][mode]} for method, group in records[0].items()}
            for mode in ('direct', 'log_affine')
        }
    return dict(domains=domains, scenes=scenes)


def compare_resolutions(low, high):
    labels = ('control', 'control zero', 'pixel', 'pixel zero')
    assert low['scenes'].keys() == high['scenes'].keys()
    for scene in low['scenes']:
        first, second = (data['scenes'][scene] for data in (low, high))
        assert all(first[key] == second[key] for key in (*KEYS, 'target_frames'))
        assert first['methods']['IncEventGS'] == second['methods']['IncEventGS']
    return {
        'widths': {'224': low, '504': high},
        'domains': {
            domain: {
                mode: {'IncEventGS': metrics['IncEventGS'], **{
                    f'{width} {label}': data['domains'][domain][mode][label]
                    for width, data in ((224, low), (504, high)) for label in labels}}
                for mode, metrics in modes.items()}
            for domain, modes in high['domains'].items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--compare-224', type=Path)
    args = parser.parse_args()
    report = summarize(args.work)
    if args.compare_224:
        report = compare_resolutions(summarize(args.compare_224), report)
    print(json.dumps(report, indent=2, allow_nan=False))
