"""Verify combined scene input identities and compare against both single changes."""

import argparse
import json
from pathlib import Path

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_event_exposure import short_report, wide_report
from summarize_visibility_fusion import indexed, read_json


def summarize(work, results, arm, phase):
    smoke, held = phase == 'smoke', phase == 'holdout'
    spec = read_json(work / 'composition.json')
    span = results / 'span_feature_readout/validation_1204/selection.json'
    exposure = results / 'event_exposure/evaluation_1204/selection.json'
    if spec['validation_manifests'] != dict(span=digest(span), exposure=digest(exposure)):
        raise ValueError('A single-arm validation decision changed')
    folder = work / f'{arm}_{phase}'
    config = read_json(folder / 'short/config.json')
    weights = spec['arms'][arm]['combined']
    if (config['steps'] or not config['known_source_intrinsics'] or bool(config.get('validation_only')) == held
            or digest(Path(config['init_head'])) != weights):
        raise ValueError('Combined checkpoint, calibration or split changed')
    reference = read_json(results / 'warm_geometry_swap/dsec.json')
    cameras_path = results / 'dsec_wide_nvs/cameras.json'
    cameras = read_json(cameras_path)['sequences']
    reference = {frames(row): row for row in reference['results']
                 if cameras[row['sequence']]['used_as_validation'] != held}
    if smoke:
        actual = {frames(row) for row in read_json(folder / 'wide.json')['results']}
        if len(actual) != 4 or not actual <= reference.keys():
            raise ValueError('Unexpected combined smoke queries')
        reference = {key: reference[key] for key in actual}
    wide = wide_report(folder / 'wide.json', reference, digest(cameras_path), weights)
    short = {}
    if held:
        for domain, expected in (('dsec', 21), ('eventscape', 463)):
            file = f'val_test_{domain}.json'
            short[domain] = indexed(read_json(folder / 'short' / file), 'sequence', 'frame')
            ref = indexed(read_json(results / 'visibility_fusion/test_visibility' / file), 'sequence', 'frame')
            short_report(short[domain], ref, expected)
    else:
        matched = indexed(read_json(folder / 'short/val_000000.json'), 'sequence', 'frame')
        frozen = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                         'sequence', 'frame')
        if smoke:
            frozen = {key: frozen[key] for key in matched}
        short_report(matched, frozen, 2 if smoke else 144)
        short = {domain: {key: row for key, row in matched.items()
                          if key[0].startswith('Town') == (domain == 'eventscape')} for domain in DOMAINS}
    result = dict(phase=phase, arm=arm, weights_sha256=weights,
                  short={name: short_metrics(list(rows.values())) for name, rows in short.items()},
                  wide={group: wide_metrics([row for key, row in wide.items() if group == 'all' or key[-1] > 50])
                        for group in ('all', 'extrapolation')})
    if smoke or held:
        return result
    single_span = read_json(span)['metrics'][arm]
    single_exposure = read_json(exposure)['metrics']['exposure']
    short_gains = {
        domain: values['nvs']['matched']['psnr'] -
        max(single['short'][domain]['nvs']['matched']['psnr'] for single in (single_span, single_exposure))
        for domain, values in result['short'].items()
    }
    wide_gains = {
        group: values['nvs']['epf_predicted']['psnr'] -
        max(single['wide'][group]['nvs']['epf_predicted']['psnr'] for single in (single_span, single_exposure))
        for group, values in result['wide'].items()
    }
    return result | dict(short_delta_vs_best=short_gains, wide_delta_vs_best=wide_gains,
                         selected=all(value >= -SHORT_PSNR_TOLERANCE for value in short_gains.values())
                         and wide_gains['all'] >= WIDE_PSNR_MIN_GAIN and wide_gains['extrapolation'] >= 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'results'):
        parser.add_argument(name, type=Path)
    parser.add_argument('arm', choices=('short', 'varying'))
    parser.add_argument('phase', choices=('smoke', 'validation', 'holdout'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = summarize(args.work, args.results, args.arm, args.phase)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
