"""Verify reloads and summarize fixed validation for the two 504 studies."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean


def read(path):
    return json.loads(path.read_bytes())


def keys(rows, fields):
    return [tuple(row.get(field) for field in fields) for row in rows]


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
    for label in (*labels, 'supervised'):
        arm = (root / f'{label}_train' if label != 'supervised'
               else root.parent / 'ray_heads_1208/supervised_train')
        short = read(arm / 'val_012000.json')
        wide_report = read(arm / 'wide.json')
        wide = wide_report['results']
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
        with (arm / 'step_012000.pt').open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        assert wide_report['weights_sha256'] == digest
        row = {'weight_sha256': digest, 'seconds': updates[-1]['elapsed_seconds']}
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

    effects = ({'query_with_predicted': delta('predicted_far', 'predicted_near'),
                'query_with_reference': delta('reference_far', 'reference_near'),
                'gauge_with_near': delta('reference_near', 'predicted_near'),
                'gauge_with_far': delta('reference_far', 'predicted_far')}
               if study == 'queries' else {'cross_view_vs_spatial': delta('feedback', 'spatial_control')})
    baseline_deltas = {arm: delta(arm, 'supervised') for arm in labels}
    eligible = [arm for arm, changes in baseline_deltas.items()
                if min(changes.values()) >= -.02 and max(changes[key] for key in ('dsec', 'eventscape', 'wide')) >= .05]
    if study == 'feedback':
        eligible = [arm for arm in eligible if arm == 'feedback'
                    and min(effects['cross_view_vs_spatial'].values()) >= -.02]
    selected = max(eligible, key=lambda arm: fmean(baseline_deltas[arm][key] for key in ('dsec', 'eventscape', 'wide')),
                   default=None)
    temporary = root / f'{study}.tmp'
    report = dict(arms=summary, effects_db=effects, deltas_from_supervised_db=baseline_deltas, selected=selected)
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
