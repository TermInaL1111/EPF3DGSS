"""Select frozen-head Q/K candidates on paired two-view and 18-view validation."""

import argparse
from pathlib import Path
import json

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_depth_gauge import DOMAINS, frames, short_metrics, wide_metrics
from summarize_visibility_fusion import indexed, read_json


BANDS = ('lowpass', 'highpass')
DEPTH_EPSILON = 1e-5
ATE_REGRESSION = .01


def short_pairs(rows, reference):
    if rows.keys() != reference.keys() or len(rows) != 144:
        raise ValueError('Expected the original 144 fixed short validation queries')
    for key, row in rows.items():
        if (row['sources'] != [key[1], key[1]+2] or row['target'] != key[1]+4
                or row['matched_source_depth_pixels'] != reference[key]['matched_source_depth_pixels']
                or abs(row['zero_psnr'] - reference[key]['zero_psnr']) > .002):
            raise ValueError(f'{key}: short identities, depth support or zero-event baseline changed')
    return {domain: short_metrics([row for (seq, _), row in rows.items()
                                   if seq.startswith('Town') == (domain == 'eventscape')]) for domain in DOMAINS}


def validation_geometry(work, trained):
    reports = {}
    expected_hashes = {'original': trained['original_geometry_sha256']}
    expected_hashes.update({arm: trained['arms'][arm]['snapshots']['12000'] for arm in BANDS})
    for domain in DOMAINS:
        report = read_json(work / f'{domain}_18_validation.json')
        manifest = read_json(work / (f'{domain}_geometry_validation_clips.json' if domain == 'dsec'
                                    else 'eventscape_geometry_validation.json'))
        if domain == 'dsec':
            expected = {(name, frames[0]) for name, seq in manifest['sequences'].items() for frames in seq['windows']}
        else:
            expected = {(name, int(index)) for name, seq in manifest['sequences'].items() for index in seq}
        if (set(indexed(report['rows'], 'sequence', 'start')) != expected
                or report['windows'] != len(expected) or report['clip_views'] != 18
                or report['recurrent_steps'] != 16
                or report['checkpoint_sha256'] != expected_hashes
                or (domain == 'dsec' and report['lidar_windows'] != len(expected))):
            raise ValueError(f'{domain}: 18-frame geometry validation coverage changed')
        key = 'scores' if domain == 'dsec' else 'summary'
        reports[domain] = dict(windows=report['windows'], manifest_sha256=digest(
            work / ('dsec_geometry_validation_clips.json' if domain == 'dsec' else 'eventscape_geometry_validation.json')),
                               report_sha256=digest(work / f'{domain}_18_validation.json'),
                               arms=report[key])
    return reports


def validation_renders(work, results):
    trained = read_json(work / 'train_audit.json')
    if trained['steps'] != 12000:
        raise ValueError('Formal Q/K selection requires 12,000 matched updates')
    cameras = results / 'dsec_wide_nvs/cameras.json'
    camera_hash = digest(cameras)
    manifest = read_json(cameras)
    original = read_json(results / 'warm_geometry_swap/dsec.json')
    short_reference = indexed(read_json(results / 'warm_geometry_interpolation/original/val_000000.json'),
                              'sequence', 'frame')
    wide_ref = {frames(row): row for row in original['results']
                if manifest['sequences'][row['sequence']]['used_as_validation']}
    if len(wide_ref) != 72 or trained['original_scene_sha256'] != original['weights_sha256']:
        raise ValueError('Original long evaluation or frozen scene changed')

    def summarize_wide(rows):
        return {group: wide_metrics([row for key, row in rows.items() if group == 'all' or key[-1] > 50])
                for group in ('all', 'extrapolation')}

    base = dict(short={domain: short_metrics([row for (seq, _), row in short_reference.items()
                                              if seq.startswith('Town') == (domain == 'eventscape')])
                       for domain in DOMAINS}, wide=summarize_wide(wide_ref))
    readouts = {}
    for arm in BANDS:
        folder = work / f'{arm}_train'
        short = short_pairs(indexed(read_json(folder / 'short_validation/val_000000.json'), 'sequence', 'frame'),
                            short_reference)
        config = read_json(folder / 'short_validation/config.json')
        expected_hash = trained['arms'][arm]['scene_sha256']
        report = read_json(folder / 'wide_validation.json')
        wide = {frames(row): row for row in report['results']}
        if (wide.keys() != wide_ref.keys() or len(report['results']) != 72
                or report['camera_manifest_sha256'] != camera_hash or report['weights_sha256'] != expected_hash
                or digest(Path(config['init_head'])) != expected_hash or config['steps']
                or not config['known_source_intrinsics'] or not config['validation_only']):
            raise ValueError(f'{arm}: window, camera or checkpoint mismatch')
        if any(row['depth_scored_pixels'] != wide_ref[key]['depth_scored_pixels']
               or abs(row['scores']['epf_zero']['psnr'] - wide_ref[key]['scores']['epf_zero']['psnr']) > .002
               for key, row in wide.items()):
            raise ValueError(f'{arm}: long label support or zero-event replay changed')
        wide = summarize_wide(wide)
        depth_delta = {d: short[d]['depth']['absrel'] - base['short'][d]['depth']['absrel'] for d in DOMAINS}
        short_delta = {d: short[d]['nvs']['matched']['psnr'] - base['short'][d]['nvs']['matched']['psnr']
                       for d in DOMAINS}
        wide_delta = {g: wide[g]['nvs']['epf_predicted']['psnr'] - base['wide'][g]['nvs']['epf_predicted']['psnr']
                      for g in wide}
        readouts[arm] = dict(short=short, wide=wide, depth_delta=depth_delta, short_psnr_delta=short_delta,
                             wide_psnr_delta=wide_delta)
    return dict(training=trained, baseline=base, arms=readouts, cameras_sha256=camera_hash)


def summarize(work, results):
    renders = validation_renders(work, results)
    geometry = validation_geometry(work, renders['training'])
    for arm, row in renders['arms'].items():
        geometry_delta = {domain: {metric: report['arms'][arm][metric] - report['arms']['original'][metric]
                                   for metric in ('absrel', 'unscaled_absrel', 'point_absrel', 'ate_m', 'pose_auc20')}
                          for domain, report in geometry.items()}
        passes = (
            all(value <= DEPTH_EPSILON for value in row['depth_delta'].values())
            and all(delta['absrel'] <= DEPTH_EPSILON and delta['ate_m'] <=
                    ATE_REGRESSION * geometry[domain]['arms']['original']['ate_m']
                    for domain, delta in geometry_delta.items())
            and any(delta['ate_m'] < 0 for delta in geometry_delta.values())
            and all(value >= -SHORT_PSNR_TOLERANCE for value in row['short_psnr_delta'].values())
            and row['wide_psnr_delta']['all'] >= WIDE_PSNR_MIN_GAIN
            and row['wide_psnr_delta']['extrapolation'] >= 0
        )
        row.update(geometry_delta=geometry_delta, passes=passes)
    return dict(training=renders['training'], geometry=geometry, baseline=renders['baseline'],
                arms=renders['arms'], cameras_sha256=renders['cameras_sha256'],
                selected=[arm for arm, row in renders['arms'].items() if row['passes']])


def held_out(work, results):
    selection_path = work / 'selection.json'
    selection = read_json(selection_path)
    selected = selection['selected']
    if not selected or any(arm not in BANDS for arm in selected):
        raise ValueError('Expected a validated Q/K readout')
    trained = selection['training']
    historical = results / 'visibility_fusion/test_visibility'
    reference = read_json(results / 'warm_geometry_swap/dsec.json')
    thun = {frames(row): row for row in reference['results'] if row['sequence'] == 'thun_00_a'}
    short_expected = {domain: indexed(read_json(historical / f'val_test_{domain}.json'), 'sequence', 'frame')
                      for domain in DOMAINS}
    short_support = {}
    renders = {}
    for arm in ('original', *selected):
        folder = work / f'{arm}_holdout'
        config = read_json(folder / 'config.json')
        expected = trained['original_scene_sha256'] if arm == 'original' else trained['arms'][arm]['scene_sha256']
        if config['steps'] or config.get('validation_only') or digest(Path(config['init_head'])) != expected:
            raise ValueError(f'{arm}: held-out short evaluation configuration changed')
        short = {}
        for domain, count in (('dsec', 21), ('eventscape', 463)):
            rows = indexed(read_json(folder / f'val_test_{domain}.json'), 'sequence', 'frame')
            if rows.keys() != short_expected[domain].keys() or len(rows) != count:
                raise ValueError(f'{arm}/{domain}: held-out window set changed')
            for key, row in rows.items():
                if row['sources'] != [key[1], key[1]+2] or row['target'] != key[1]+4:
                    raise ValueError(f'{arm}/{key}: held-out frame IDs changed')
                observed = (row['matched_source_depth_pixels'], row['zero_psnr'])
                if arm == 'original':
                    short_support[key] = observed
                elif observed[0] != short_support[key][0] or abs(observed[1] - short_support[key][1]) > .002:
                    raise ValueError(f'{arm}/{key}: held-out support or zero-input replay changed')
            short[domain] = short_metrics(list(rows.values()))
        wide = read_json(folder / 'wide_holdout.json')
        pairs = {frames(row): row for row in wide['results']}
        if (pairs.keys() != thun.keys() or len(wide['results']) != 12 or wide['weights_sha256'] != expected
                or wide['camera_manifest_sha256'] != selection['cameras_sha256']
                or any(row['depth_scored_pixels'] != thun[key]['depth_scored_pixels'] for key, row in pairs.items())):
            raise ValueError(f'{arm}: held-out long-window protocol changed')
        renders[arm] = dict(short=short, wide=wide_metrics(list(pairs.values())))
    expected_geometry = {'original': trained['original_geometry_sha256']}
    expected_geometry.update({arm: trained['arms'][arm]['snapshots']['12000'] for arm in BANDS})
    protocol = read_json(work / 'geometry_protocol.json')
    geometry = {}
    for domain, count, key in (('dsec', 6, 'scores'), ('eventscape', 948, 'summary')):
        report = read_json(work / f'{domain}_18_holdout.json')
        if report['windows'] != count or report['checkpoint_sha256'] != expected_geometry:
            raise ValueError(f'{domain}: held-out 18-frame coverage or geometry weights changed')
        if domain == 'dsec':
            reference = read_json(work / 'dsec_geometry_holdout_clips.json')
            expected = {(name, tuple(clip)) for name, row in reference['sequences'].items() for clip in row['windows']}
            actual = {(row['sequence'], tuple(row['frames'])) for row in report['rows']}
            if actual != expected or {name for name, _ in actual} != {'thun_00_a'}:
                raise ValueError('The strict DSEC geometry evaluation must contain only locked Thun frames')
        else:
            source, = (Path(path) for path in protocol['inputs'] if path.endswith('/geometry_test.json'))
            if digest(source) != protocol['inputs'][str(source)]:
                raise ValueError('The EventScape held-out geometry manifest changed')
            reference = read_json(source)['sequences']
            expected = {(name, int(start)) for name, clips in reference.items() for start in clips}
            actual = set(indexed(report['rows'], 'sequence', 'start'))
            if actual != expected:
                raise ValueError('The strict EventScape geometry frame IDs changed')
        geometry[domain] = dict(windows=count, arms=report[key])
    return dict(selected=selected, selection_sha256=digest(selection_path), renders=renders, geometry=geometry)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'results', 'out'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--holdout', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    summarizer = held_out if args.holdout else validation_renders if args.render_only else summarize
    report = summarizer(args.work, args.results)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
