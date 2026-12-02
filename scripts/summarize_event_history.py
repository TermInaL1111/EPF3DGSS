"""Replay the paired, fixed-geometry event appearance history comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

from summarize_visibility_fusion import indexed, read_json, score
from summarize_multiscene_gaussians import METRICS


def compare(root, legacy):
    counts = (0, 3, 7)
    reports = {count: read_json(root / str(count) / 'comparison.json') for count in counts}
    configs = {count: read_json(root / str(count) / 'config.json') for count in counts}
    identity_fields = ('upstream_commit', 'weights_sha256', 'windows')
    reference = reports[0]['event_source_intensity']
    reference_config = {k: v for k, v in configs[0].items() if k not in ('out', 'event_source_intensity')}
    for count, report in reports.items():
        inputs = report['event_source_intensity']
        config = {k: v for k, v in configs[count].items() if k not in ('out', 'event_source_intensity')}
        if (report['sha256'] != reports[0]['sha256'] or config != reference_config
                or inputs['history_packets'] != count
                or any(inputs[key] != reference[key] for key in identity_fields)):
            raise ValueError(f'History {count}: changes beyond reconstruction history')
    observations = {}
    for count, report in reports.items():
        inputs = report['event_source_intensity']
        observations[count] = {tuple(window): views for window, views in
                               zip(inputs['windows'], inputs['observations'], strict=True)}
    for count, windows in observations.items():
        for key, views in windows.items():
            for short, current in zip(observations[0][key], views, strict=True):
                if current['event_counts'][-1] != short['event_counts'][-1]:
                    raise ValueError(f'Source packet length changed in {key} at history {count}')

    summary = {}
    for domain in ('dsec', 'eventscape'):
        name = f'val_test_{domain}.json'
        arms = {count: indexed(read_json(root / str(count) / name), 'sequence', 'frame')
                for count in counts}
        old = indexed(read_json(legacy / name), 'sequence', 'frame')
        if any(list(rows) != list(old) for rows in arms.values()):
            raise ValueError(f'{domain}: window IDs differ from the locked short-packet evaluation')
        modes = ('event_color', 'event_color_blend', 'event_color_matched', 'event_high_frequency')
        results = {}
        for count, rows in arms.items():
            if any(abs(score(row, 'matched', metric) - score(old[key], 'matched', metric)) > .001
                   for key, row in rows.items() for metric in METRICS):
                raise ValueError(f'{domain}: frozen baseline drift at history {count}')
            views = [view for key in rows for view in observations[count][key]]
            measures = {}
            for mode in modes:
                values = {metric: fmean(row['render_attribute_controls'][mode][metric]
                                       for row in rows.values()) for metric in METRICS}
                deltas = [row['render_attribute_controls'][mode]['psnr']
                          - arms[0][key]['render_attribute_controls'][mode]['psnr']
                          for key, row in rows.items()]
                if count == 0:
                    drift = {metric: max(abs(row['render_attribute_controls'][mode][metric]
                                             - old[key]['render_attribute_controls'][mode][metric])
                                         for key, row in rows.items()) for metric in METRICS}
                    if max(drift.values()) > .002:
                        raise ValueError(f'{domain}: short-packet replay drift in {mode}: {drift}')
                measures[mode] = dict(metrics=values, mean_psnr_change_vs_short=fmean(deltas),
                                      wins_vs_short=sum(delta > 0 for delta in deltas))
            results[count] = dict(
                median_lookback_ms=median(view['lookback_us'] for view in views) / 1000,
                median_event_count=median(sum(view['event_counts']) for view in views),
                source_views_with_full_history=sum(len(view['event_counts']) == count + 1 for view in views),
                modes=measures,
            )
        summary[domain] = dict(windows=len(old),
                               baseline=reports[0]['results'][domain]['means']['matched'],
                               arms=results)
    return dict(protocol='direct grayscale; frozen predicted geometry and known intrinsics',
                run_reports_sha256={count: sha256((root / str(count) / 'comparison.json').read_bytes()).hexdigest()
                                    for count in counts},
                results=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'legacy', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.root, args.legacy)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
