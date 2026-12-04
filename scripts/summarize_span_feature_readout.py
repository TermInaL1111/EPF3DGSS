"""Verify that the span experiment changes only the second training source."""

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_validation_event_gain import compare, index as index_scores
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import frames, short_metrics, wide_metrics
from summarize_event_exposure import short_report, wide_report
from summarize_feature_readout import checkpoints
from summarize_visibility_fusion import indexed, read_json, score


def summarize(work, results, phase):
    smoke = phase == 'smoke'
    arms = {name: work / f'{name}_{phase}' for name in ('short', 'varying')}
    configs = {name: read_json(folder / 'config.json') for name, folder in arms.items()}
    manifest_path = work / 'dsec_train.json'
    manifest_hash = digest(manifest_path)
    manifest = read_json(manifest_path)
    anchor_counts = {sequence: len(row['anchors']) for sequence, row in manifest['sequences'].items()}
    for name, config in configs.items():
        if config.pop('dsec_span_sources') != name or config['dsec_span_training_sha256'] != manifest_hash:
            raise ValueError(f'Unexpected source-span configuration for {name}')
        config.pop('out')
    if configs['short'] != configs['varying']:
        raise ValueError('Both arms must use the same training configuration')

    audits, rows = {}, {}
    for name, folder in arms.items():
        audits[name], rows[name] = checkpoints(folder, 'smoke' if smoke else 'validation')
    steps = len(rows['short'])
    targets = {(int(span), target) for span, offsets in manifest['source_span_to_targets'].items()
               if int(span) > 2 for target in offsets}
    matching = Counter()
    for short_row, varying_row in zip(rows['short'], rows['varying'], strict=True):
        keys = ('step', 'sequence', 'frame')
        if any(short_row[key] != varying_row[key] for key in keys):
            raise ValueError('Training schedules differ')
        sequence = short_row['sequence']
        if not sequence.startswith('DSEC-span/'):
            continue
        index = short_row['frame']
        span = varying_row['sources'][1] - index
        target = varying_row['target'] - index
        if (short_row['sources'] != [index, index + 2] or varying_row['sources'][0] != index
                or short_row['target'] != varying_row['target'] or (span, target) not in targets
                or str(index) not in manifest['sequences'][sequence.split('/', 1)[1]]['anchors']):
            raise ValueError(f'Matched source or query changed at {sequence}/{index}')
        matching[(span, target)] += 1
    if not matching or (not smoke and matching.keys() != targets):
        raise ValueError('Training did not cover the expected source spans')

    short_original = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                             'sequence', 'frame')
    wide_original = read_json(results / 'warm_geometry_swap/dsec.json')
    camera_path = results / 'dsec_wide_nvs/cameras.json'
    cameras = read_json(camera_path)
    long_rows = {frames(row): row for row in wide_original['results']
                 if cameras['sequences'][row['sequence']]['used_as_validation']}
    short_rows = {}
    wide_rows = {}
    for name, folder in arms.items():
        initial = indexed(read_json(folder / 'val_000000.json'), 'sequence', 'frame')
        short_rows[name] = indexed(read_json(folder / f'val_{steps:06}.json'), 'sequence', 'frame')
        wide = read_json(folder / f'wide_{phase}.json')
        wide_rows[name] = {frames(row): row for row in wide['results']}
        if (short_rows[name].keys() != initial.keys() or initial.keys() - short_original.keys()
                or len(initial) != (2 if smoke else 144)
                or len(wide_rows[name]) != len(wide['results']) or len(wide_rows[name]) != (4 if smoke else 72)
                or wide_rows[name].keys() - long_rows.keys()
                or wide['camera_manifest_sha256'] != digest(camera_path)
                or wide['weights_sha256'] != audits[name]['snapshots'][str(steps)]
                or audits[name]['original'] != wide_original['weights_sha256']):
            raise ValueError(f'{name}: evaluation cohort, camera manifest or weights changed')
        for key, row in initial.items():
            if any(abs(score(row, mode, 'psnr') - score(short_original[key], mode, 'psnr')) > .002
                   for mode in ('matched', 'zero')):
                raise ValueError(f'{name}/{key}: initialization differs from the original')
            for field in ('pixels', 'absrel', 'metric_absrel', 'delta1'):
                column = f'matched_source_depth_{field}'
                if row[column] != short_rows[name][key][column]:
                    raise ValueError(f'{name}/{key}: frozen short depth changed')
        for key, row in wide_rows[name].items():
            audit = row['feature_readout_audit']
            if set(audit) != {'epf_predicted', 'epf_zero'} or row['depth_scored_pixels'] != long_rows[key]['depth_scored_pixels']:
                raise ValueError(f'{name}/{key}: frozen long validation support changed')
            reference = long_rows[key]['metric_geometry']['epf_predicted']
            current = row['metric_geometry']['epf_predicted']
            if any(abs(value - current[metric]) > 2e-4 for metric, value in reference.items()):
                raise ValueError(f'{name}/{key}: frozen long geometry changed')

    short_keys = short_rows['short'].keys()
    wide_keys = wide_rows['short'].keys()
    if short_keys != short_rows['varying'].keys() or wide_keys != wide_rows['varying'].keys():
        raise ValueError('Validation query IDs differ across arms')
    short_rows['original'], wide_rows['original'] = short_original, long_rows
    report = dict(phase=phase, manifest_sha256=manifest_hash, training_anchors=anchor_counts,
                  matched_draws={f'{span}/{target}': count for (span, target), count in sorted(matching.items())},
                  checkpoints=audits, short_queries=len(short_keys), wide_queries=len(wide_keys))
    if smoke:
        return report

    metrics = {
        name: dict(
            short={domain: short_metrics([short_rows[name][key] for key in sorted(short_keys)
                                          if key[0].startswith('Town') == (domain == 'eventscape')])
                   for domain in ('dsec', 'eventscape')},
            wide={group: wide_metrics([wide_rows[name][key] for key in sorted(wide_keys)
                                       if group == 'all' or key[-1] > 50])
                  for group in ('all', 'extrapolation')},
        ) for name in ('original', 'short', 'varying')
    }
    selection = {}
    for name in arms:
        short_delta = {domain: metrics[name]['short'][domain]['nvs']['matched']['psnr']
                       - baseline['nvs']['matched']['psnr']
                       for domain, baseline in metrics['original']['short'].items()}
        wide_delta = {group: metrics[name]['wide'][group]['nvs']['epf_predicted']['psnr']
                      - baseline['nvs']['epf_predicted']['psnr']
                      for group, baseline in metrics['original']['wide'].items()}
        selection[name] = dict(short_delta=short_delta, wide_delta=wide_delta,
                               selected=all(delta >= -SHORT_PSNR_TOLERANCE for delta in short_delta.values())
                               and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
    paired_wide = {name: index_scores(wide_rows[name].values(), wide=True) for name in arms}
    long_effect = {
        group: compare(paired_wide['varying'], paired_wide['short'],
                       {key for key in wide_keys if offset is None or key[-1] == offset})
        for group, offset in [('all', None), *((str(value), value) for value in cameras['target_offsets'])]
    }
    return report | dict(metrics=metrics, selection=selection, varying_vs_short=long_effect,
                         varying_selected=selection['varying']['selected']
                         and long_effect['all']['real_delta_db'] > 0)


def holdout(work, results):
    selection_path = work / 'selection.json'
    selection = read_json(selection_path)
    candidates = [name for name, passed in (('short', selection['selection']['short']['selected']),
                                             ('varying', selection['varying_selected'])) if passed]
    if not candidates:
        raise ValueError('No matched-span candidate passed validation')
    names = ['original', *candidates]
    original = read_json(results / 'warm_geometry_swap/dsec.json')
    reference = {frames(row): row for row in original['results'] if row['sequence'] == 'thun_00_a'}
    if len(reference) != 12:
        raise ValueError('Expected twelve Thun long queries')
    short_reference = {}
    scores = {}
    for arm in names:
        folder = work / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        weights = (original['weights_sha256'] if arm == 'original' else
                   selection['checkpoints'][arm]['snapshots']['12000'])
        if (config['steps'] or config.get('validation_only') or not config['known_source_intrinsics']
                or digest(Path(config['init_head'])) != weights):
            raise ValueError(f'{arm}: held-out checkpoint or protocol changed')
        short_by_domain = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            file = f'val_test_{domain}.json'
            rows = indexed(read_json(folder / file), 'sequence', 'frame')
            if arm == 'original':
                locked = indexed(read_json(results / 'visibility_fusion/test_visibility' / file), 'sequence', 'frame')
                short_report(rows, locked, count)
                short_reference[domain] = rows
            else:
                short_report(rows, short_reference[domain], count)
            short_by_domain[domain] = short_metrics(list(rows.values()))
        camera_hash = digest(results / 'dsec_wide_nvs/cameras.json')
        wide = wide_report(folder / 'wide.json', reference, camera_hash, weights)
        scores[arm] = dict(short=short_by_domain,
                           wide={group: wide_metrics([row for key, row in wide.items()
                                                      if group == 'all' or key[-1] > 50])
                                 for group in ('all', 'extrapolation')})
    return dict(selected=candidates, selection_sha256=digest(selection_path), scores=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'train', 'holdout'))
    for name in ('work', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = holdout(args.work, args.results) if args.phase == 'holdout' else summarize(args.work, args.results, args.phase)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
