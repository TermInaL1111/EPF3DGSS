"""Score frozen source-logit blends on the registered validation windows."""

import argparse
import json
from pathlib import Path

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_event_exposure import short_report, wide_report
from summarize_visibility_fusion import indexed, read_json


def summarize(work, source, results, phase):
    smoke = phase == 'smoke'
    archived = results / 'source_raster_color/details_4k_1204'
    if smoke:
        inputs = read_json(archived / 'training.json')['arms']
        comparisons = {arm: indexed(read_json(archived / arm / 'val_000000.json'), 'sequence', 'frame')
                       for arm in ('original', 'query', 'aligned')}
    else:
        baseline = read_json(source / 'selection.json')
        inputs = baseline['audits']
        comparisons = {arm: indexed(read_json(source / f'{arm}_train' / 'val_012000.json'), 'sequence', 'frame')
                       for arm in ('query', 'aligned')}
        comparisons['original'] = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                                          'sequence', 'frame')
    camera_manifest = results / 'dsec_wide_nvs/cameras.json'
    validation_names = {name for name, row in read_json(camera_manifest)['sequences'].items()
                        if row['used_as_validation']}
    reference_wide = {frames(row): row for row in read_json(results / 'warm_geometry_swap/dsec.json')['results']
                      if row['sequence'] in validation_names}
    arms = {}
    for fraction in ('0.25', '0.5'):
        folder = work / f'{fraction}_{phase}'
        manifest = read_json(folder / 'weights.json')
        step = 4000 if smoke else 12000
        expected = {arm: inputs[arm]['weights'][str(step)] for arm in ('query', 'aligned')}
        config = read_json(folder / 'short/config.json')
        if (manifest['step'] != step or manifest['fraction'] != float(fraction) or manifest['input_sha256'] != expected
                or manifest['saved_sha256'] != digest(Path(config['init_head']))
                or config['steps'] or not config['validation_only'] or not config['known_source_intrinsics']
                or not config['report_source_raster']):
            raise ValueError(f'{fraction}: blend inputs or evaluation configuration changed')
        rows = indexed(read_json(folder / 'short/val_000000.json'), 'sequence', 'frame')
        arm_short = {}
        for arm, reference in comparisons.items():
            short_report(rows, {key: reference[key] for key in rows} if smoke else reference, 2 if smoke else 144)
            if any(ref['matched_source_depth_pixels'] != rows[key]['matched_source_depth_pixels']
                   or abs(ref['matched_source_depth_absrel'] - rows[key]['matched_source_depth_absrel']) > 1e-5
                   for key, ref in reference.items() if key in rows):
                raise ValueError(f'{fraction} vs {arm}: source geometry changed')
            arm_short[arm] = {
                domain: short_metrics([reference[key] for key in rows if key[0].startswith('Town') == (domain == 'eventscape')])
                for domain in DOMAINS
            }
        short = {domain: short_metrics([row for key, row in rows.items()
                                       if key[0].startswith('Town') == (domain == 'eventscape')])
                 for domain in DOMAINS}
        if smoke:
            smoke_keys = {frames(row) for row in read_json(folder / 'wide.json')['results']}
            if len(smoke_keys) != 4 or not smoke_keys <= reference_wide.keys():
                raise ValueError('Expected four registered Zurich smoke queries')
            wide_reference = {key: reference_wide[key] for key in smoke_keys}
        else:
            wide_reference = reference_wide
        views = wide_report(folder / 'wide.json', wide_reference, digest(camera_manifest), manifest['saved_sha256'])
        if any(row['metric_geometry']['epf_predicted'] != wide_reference[key]['metric_geometry']['epf_predicted']
               or row['depth_scored_pixels'] != wide_reference[key]['depth_scored_pixels'] for key, row in views.items()):
            raise ValueError(f'{fraction}: Zurich geometry or the source depth support changed')
        wide = {group: wide_metrics([row for key, row in views.items() if group == 'all' or key[-1] > 50])
                for group in ('all', 'extrapolation') if group == 'all' or any(key[-1] > 50 for key in views)}
        short_delta = {domain: short[domain]['nvs']['matched']['psnr'] - max(
            report[domain]['nvs']['matched']['psnr'] for report in arm_short.values()) for domain in DOMAINS}
        report = dict(inputs=manifest, short=short, short_delta=short_delta, wide=wide)
        if not smoke:
            wide_delta = {group: row['nvs']['epf_predicted']['psnr'] - max(
                control['wide'][group]['nvs']['epf_predicted']['psnr'] for control in baseline['metrics'].values())
                          for group, row in wide.items()}
            report.update(wide_delta=wide_delta,
                          selected=(min(short_delta.values()) >= -SHORT_PSNR_TOLERANCE
                                    and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0))
        arms[fraction] = report
    return dict(phase=phase, camera_sha256=digest(camera_manifest), arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'validation'))
    for name in ('work', 'source', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = summarize(args.work, args.source, args.results, args.phase)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
