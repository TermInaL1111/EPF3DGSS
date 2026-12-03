"""Recompute paired feature-swap metrics and enforce the preregistered validation gate."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from select_geometry_interpolation import DEPTH, SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN, digest
from summarize_visibility_fusion import METRICS, indexed, read_json, score


def check_replay(rows, baseline, label, archived_label=None):
    error = max(abs(score(row, label, 'psnr') - score(baseline[key], archived_label or label, 'psnr'))
                for key, row in rows.items())
    if error > .002:
        raise ValueError(f'{label}: baseline replay differs by {error:.6f} dB')
    return error


def pair(rows, baseline_label, zero_label):
    labels = (baseline_label, f'{baseline_label}_features', zero_label, f'{zero_label}_features')
    means = {label: {metric: fmean(score(row, label, metric) for row in rows.values())
                     for metric in METRICS} for label in labels}
    deltas = {label: {metric: means[f'{label}_features'][metric] - means[label][metric]
                     for metric in METRICS} for label in (baseline_label, zero_label)}
    improved = sum(score(row, labels[1], 'psnr') > score(row, labels[0], 'psnr') for row in rows.values())
    return dict(queries=len(rows), means=means, delta=deltas, improved_real_psnr=improved)


def hashes(file):
    return {Path(path).parent.name + '/' + Path(path).name: value
            for value, path in (line.split(None, 1) for line in file.read_text().splitlines())}


def summarize(work, results, phase, qk_donor=None):
    validation = phase == 'validation'
    config = read_json(work / 'short/config.json')
    if config['steps'] != 0 or bool(config.get('validation_only')) != validation or not config['known_source_intrinsics']:
        raise ValueError('Short-window split or frozen evaluation protocol changed')
    wide = read_json(work / 'wide.json')
    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    manifest_path = results / 'dsec_wide_nvs/cameras.json'
    if any(wide[key] != prior[key] for key in ('weights_sha256', 'camera_manifest_sha256')):
        raise ValueError('Wide baseline weights or camera manifest changed')
    donor_hash = qk_donor['scene_sha256'] if qk_donor is not None else prior['geometry_swap_sha256']
    if wide['camera_manifest_sha256'] != digest(manifest_path) or wide['feature_swap_sha256'] != donor_hash:
        raise ValueError('Wide manifest or feature donor differs from the archived one')
    short_hashes, wide_hashes = (hashes(work / f'{name}.sha256') for name in ('short', 'wide'))
    for key, expected in (('init_head', wide['weights_sha256']), ('feature_swap', wide['feature_swap_sha256'])):
        path = Path(config[key])
        name = f'{path.parent.name}/{path.name}'
        if short_hashes[name] != expected or wide_hashes[name] != expected:
            raise ValueError(f'{key} differs between short and wide evaluations')
    for domain in ('dsec_temporal_cameras', 'eventscape_rgbd_cameras'):
        file = results / f'source_view_supervision/camera_manifests/{domain}' / ('val.json' if validation else 'test.json')
        if digest(file) != short_hashes[f'{domain}/{file.name}']:
            raise ValueError(f'{domain}: short camera manifests changed')

    manifest = read_json(manifest_path)
    expected_wide = {
        (name, tuple(window['frames'][i] for i in manifest['source_offsets']), window['frames'][offset], offset)
        for name, sequence in manifest['sequences'].items() if sequence['used_as_validation'] == validation
        for window in sequence['windows'] for offset in manifest['target_offsets']
    }

    def wide_key(row):
        return row['sequence'], tuple(row['sources']), row['target'], row['target_offset']

    wide_rows = {wide_key(row): row for row in wide['results']}
    if wide_rows.keys() != expected_wide or len(wide_rows) != len(wide['results']) or len(wide_rows) != (72 if validation else 12):
        raise ValueError('Wide query identities differ from the fixed cohort')
    archived = {wide_key(row): row for row in prior['results']}
    wide_scores = {key: row['scores'] for key, row in wide_rows.items()}
    wide_baseline = {key: archived[key]['scores'] for key in wide_scores}
    wide_replay = {label: check_replay(wide_scores, wide_baseline, label) for label in ('epf_predicted', 'epf_zero')}
    for row in wide_rows.values():
        if row['metric_geometry']['epf_predicted'] != row['metric_geometry']['epf_predicted_features']:
            raise ValueError('Wide geometry metrics changed')

    wide_summary = {}
    for group, condition in (('all', lambda key: True), ('interpolation', lambda key: key[-1] < 50),
                             ('extrapolation', lambda key: key[-1] > 50)):
        group_scores = {key: row for key, row in wide_scores.items() if condition(key)}
        wide_summary[group] = pair(group_scores, 'epf_predicted', 'epf_zero')
        if validation and qk_donor is None:
            wide_summary[group]['table56_feature_delta_given_pose_depth'] = fmean(
                wide_baseline[key]['epf_warm_pose_depth_features']['psnr']
                - wide_baseline[key]['epf_warm_pose_depth']['psnr'] for key in group_scores)

    short_summary, short_replay = {}, {}
    for domain, count in (('dsec', 27 if validation else 21), ('eventscape', 117 if validation else 463)):
        if validation:
            file = 'val_000000.json'
            baseline = read_json(results / 'warm_geometry_interpolation/original' / file)
        else:
            file = f'val_test_{domain}.json'
            baseline = read_json(results / 'visibility_fusion/test_visibility' / file)
        by_domain = lambda rows: [row for row in rows if row['sequence'].startswith('Town') == (domain == 'eventscape')]
        rows = indexed(by_domain(read_json(work / 'short' / file)), 'sequence', 'frame')
        reference = indexed(by_domain(baseline), 'sequence', 'frame')
        if rows.keys() != reference.keys() or len(rows) != count:
            raise ValueError(f'{domain}: short query cohort changed')
        for key, row in rows.items():
            if (row['sources'] != [key[1], key[1] + 2] or row['target'] != key[1] + 4
                    or any(row[f'{label}_features']['gaussian_count'] != row[f'{label}_gaussian_count']
                           for label in ('matched', 'zero'))):
                raise ValueError(f'{key}: short frame identities or Gaussian counts changed')
        short_summary[domain] = pair(rows, 'matched', 'zero')
        short_replay[domain] = {label: check_replay(rows, reference, label) for label in ('matched', 'zero')}
        if validation:
            for key, row in rows.items():
                if row['matched_source_depth_pixels'] != reference[key]['matched_source_depth_pixels']:
                    raise ValueError(f'{key}: depth support changed')
            labelled = [row for row in rows.values() if row['matched_source_depth_pixels']]
            short_summary[domain]['fixed_depth'] = {metric: fmean(row[f'matched_{metric}'] for row in labelled)
                                                     for metric in DEPTH}
    rule = dict(max_short_psnr_regression=SHORT_PSNR_TOLERANCE, minimum_wide_psnr_gain=WIDE_PSNR_MIN_GAIN,
                require_fixed_geometry=True, require_nonworse_wide_extrapolation=True)
    selected = (all(row['delta']['matched']['psnr'] >= -SHORT_PSNR_TOLERANCE for row in short_summary.values())
                and wide_summary['all']['delta']['epf_predicted']['psnr'] >= WIDE_PSNR_MIN_GAIN
                and wide_summary['extrapolation']['delta']['epf_predicted']['psnr'] >= 0)
    report = dict(phase=phase, selected=selected, rule=rule, short=short_summary, wide=wide_summary,
                short_hashes=short_hashes, wide_hashes=wide_hashes,
                short_max_replay_psnr_error=short_replay, wide_max_replay_psnr_error=wide_replay)
    if qk_donor is not None:
        report['qk_donor'] = qk_donor
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('validation', 'holdout'))
    for arg in ('work', 'results', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--qk-audit', type=Path)
    parser.add_argument('--qk-band', choices=('highpass', 'lowpass'))
    args = parser.parse_args()
    if bool(args.qk_audit) != bool(args.qk_band):
        parser.error('A Q/K donor requires both its training audit and band')
    donor = None
    if args.qk_audit:
        audit = read_json(args.qk_audit)
        if audit['steps'] != 12000:
            raise ValueError('Expected the matched Q/K 12k training audit')
        donor = {'band': args.qk_band, **audit['arms'][args.qk_band]}
    result = summarize(args.work, args.results, args.phase, donor)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
