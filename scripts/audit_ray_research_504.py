"""Verify reloads and summarize fixed validation for the two 504 studies."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

from audit_validation_event_gain import compare, index


def read(path):
    return json.loads(path.read_bytes())


def keys(rows, fields):
    return [tuple(row.get(field) for field in fields) for row in rows]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def reload(root, arm):
    smoke = read(root / f'{arm}_smoke/val_000024.json')
    loaded = read(root / f'{arm}_reload/val_000000.json')
    identity = ('sequence', 'frame', 'sources', 'target', 'matched_gaussian_count', 'zero_gaussian_count')
    assert len(smoke) == 4 and keys(smoke, identity) == keys(loaded, identity)
    for a, b in zip(smoke, loaded, strict=True):
        assert a['matched_gaussian_count'] == 192000 and a['zero_gaussian_count'] == 192000
        assert max(abs(a[key] - b[key]) for key in ('matched_psnr', 'zero_psnr')) < .002
    updates = [json.loads(line) for line in (root / f'{arm}_smoke/train.jsonl').read_text().splitlines()]
    if arm in ('feedback', 'spatial_control'):
        assert any(row['feedback_coverage'] > 0 for row in updates)
        assert any(value > 0 for row in updates for name, value in row.get('parameter_grad_norms', {}).items()
                   if name.startswith('gs_head.coarse_feedback.'))
    if arm.startswith('reference_'):
        assert any(abs(row['training_camera_gauge'] - 1.) > .01 for row in updates)
    print(arm, 'reload verified', flush=True)


def summarize(root, study):
    labels = (('predicted_near', 'predicted_far', 'reference_near', 'reference_far')
              if study == 'queries' else ('spatial_control', 'feedback'))
    validation_keys = wide_keys = schedule = None
    training = {}
    summary = {}
    short_indexes, wide_indexes = {}, {}
    camera_path = root.parent / 'dsec_wide_nvs/cameras.json'
    camera_hash = digest(camera_path)
    manifest = read(camera_path)
    expected_queries = {
        (name, tuple(window['frames'][idx] for idx in manifest['source_offsets']), window['frames'][offset], offset)
        for name, sequence in manifest['sequences'].items() if sequence['used_as_validation']
        for window in sequence['windows'] for offset in manifest['target_offsets']
    }
    for label in (*labels, 'supervised'):
        arm = (root / f'{label}_train' if label != 'supervised'
               else root.parent / 'ray_heads_1208/supervised_train')
        short = read(arm / 'val_012000.json')
        wide_report = read(arm / 'wide.json')
        wide = wide_report['results']
        short_indexes[label] = index(short, wide=False)
        wide_indexes[label] = index(wide, wide=True)
        assert wide_report['camera_manifest_sha256'] == camera_hash
        assert wide_indexes[label].keys() == expected_queries
        assert all(r['matched_gaussian_count'] == r['zero_gaussian_count'] == 192000 for r in short)
        updates = [json.loads(row) for row in (arm / 'train.jsonl').read_text().splitlines()]
        identity = keys(short, ('sequence', 'frame', 'sources', 'target'))
        queries = keys(wide, ('sequence', 'sources', 'target', 'target_offset'))
        order = keys(updates, ('step', 'sequence', 'frame', 'sources'))
        assert len(short) == 144 and len(wide) == 72 and len(updates) == 12000
        if validation_keys is None:
            validation_keys, wide_keys, schedule = identity, queries, order
        assert validation_keys == identity and wide_keys == queries
        if label != 'supervised':
            assert schedule == order
        training[label] = updates
        weight_hash = digest(arm / 'step_012000.pt')
        assert wide_report['weights_sha256'] == weight_hash
        row = {'weight_sha256': weight_hash, 'seconds': updates[-1]['elapsed_seconds']}
        for domain in ('dsec', 'eventscape'):
            windows = [r for r in short if r['sequence'].startswith('Town') == (domain == 'eventscape')]
            assert len(windows) == (27 if domain == 'dsec' else 117), keys(short[:4], ('sequence',))
            row[domain] = {k: fmean(r[k] for r in windows) for k in
                           ('matched_psnr', 'matched_ssim', 'matched_lpips_vgg', 'matched_lpips_alex',
                            'zero_psnr', 'zero_ssim', 'zero_lpips_vgg', 'zero_lpips_alex')}
            for stat in ('matched_source_depth_absrel', 'matched_source_depth_metric_absrel'):
                row[domain][stat] = fmean(r[stat] for r in windows if stat in r)
        for area, windows in [('wide', wide), ('extrapolation', [r for r in wide if r['target_offset'] == 60])]:
            assert len(windows) == (72 if area == 'wide' else 18)
            row[area] = {key: fmean(r['scores']['epf_predicted'][key] for r in windows)
                         for key in ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex', 'low_fraction')}
            row[area]['zero'] = {key: fmean(r['scores']['epf_zero'][key] for r in windows)
                                 for key in ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')}
            for key in ('metric_point_absrel', 'point_absrel', 'displacement_absolute_error_m',
                        'translation_direction_error_deg', 'pose_auc20'):
                row[area][key] = fmean(r['metric_geometry']['epf_predicted'][key] for r in windows)
        summary[label] = row
    if study == 'queries':
        for view in ('near', 'far'):
            assert keys(training[f'predicted_{view}'], ('target',)) == keys(training[f'reference_{view}'], ('target',))
        assert keys(training['predicted_near'], ('target',)) != keys(training['predicted_far'], ('target',))
    groups = {'dsec': 'matched_psnr', 'eventscape': 'matched_psnr', 'wide': 'psnr', 'extrapolation': 'psnr'}

    def delta(first, second):
        return {name: summary[first][name][key] - summary[second][name][key] for name, key in groups.items()}

    contrasts = ({'query_with_predicted': ('predicted_far', 'predicted_near'),
                  'query_with_reference': ('reference_far', 'reference_near'),
                  'gauge_with_near': ('reference_near', 'predicted_near'),
                  'gauge_with_far': ('reference_far', 'predicted_far')}
                 if study == 'queries' else {'cross_view_vs_spatial': ('feedback', 'spatial_control')})
    effects = {name: delta(*arms) for name, arms in contrasts.items()}
    baseline_deltas = {arm: delta(arm, 'supervised') for arm in labels}
    eligible = [arm for arm, changes in baseline_deltas.items()
                if min(changes.values()) >= -.02 and max(changes[key] for key in ('dsec', 'eventscape', 'wide')) >= .05]
    if study == 'feedback':
        eligible = [arm for arm in eligible if arm == 'feedback'
                    and min(effects['cross_view_vs_spatial'].values()) >= -.02]
    selected = max(eligible, key=lambda arm: fmean(baseline_deltas[arm][key] for key in ('dsec', 'eventscape', 'wide')),
                   default=None)
    temporary = root / f'{study}.tmp'
    short_domains = {name: {key for key in short_indexes['supervised'] if key[0].startswith('Town') == (name == 'eventscape')}
                     for name in ('dsec', 'eventscape')}
    wide_domains = {'wide': expected_queries, 'extrapolation': {key for key in expected_queries if key[-1] == 60}}
    comparisons = contrasts | {f'{arm}_vs_supervised': (arm, 'supervised') for arm in labels}
    paired = {}
    for name, (candidate, reference) in comparisons.items():
        paired[name] = dict(candidate=candidate, reference=reference)
        for indexes, cohorts in ((short_indexes, short_domains), (wide_indexes, wide_domains)):
            for domain, cohort in cohorts.items():
                paired[name][domain] = compare(indexes[candidate], indexes[reference], cohort)
    report = dict(arms=summary, effects_db=effects, deltas_from_supervised_db=baseline_deltas, selected=selected,
                  camera_manifest_sha256=camera_hash,
                  paired_psnr=dict(bootstrap_unit='sequence', draws=10000, seed=1203, comparisons=paired))
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(root / f'{study}.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('queries', 'feedback', 'reload'))
    parser.add_argument('root', type=Path)
    parser.add_argument('arm', nargs='?')
    args = parser.parse_args()
    if args.study == 'reload':
        reload(args.root, args.arm)
    else:
        summarize(args.root, args.study)
