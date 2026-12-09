"""Verify reloads and summarize fixed validation for the two 504 studies."""

import argparse
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

from audit_nvs_holdout_rasters import verify_rasters
from audit_validation_event_gain import compare, index


LABELS = {
    'queries': ('predicted_near', 'predicted_far', 'reference_near', 'reference_far'),
    'feedback': ('spatial_control', 'feedback'),
    'contrast': ('contrast_control', 'contrast_normalized'),
}
EVENT_OBSERVATION_FIELDS = ('source_events', 'source_event_pixels', 'source_event_counts_sha256')
FACTORIAL_CONTRASTS = {
    'reference_camera_main': ({'reference_near': .5, 'reference_far': .5},
                              {'predicted_near': .5, 'predicted_far': .5}),
    'far_query_main': ({'predicted_far': .5, 'reference_far': .5},
                       {'predicted_near': .5, 'reference_near': .5}),
    'camera_query_interaction': ({'reference_far': 1., 'predicted_near': 1.},
                                 {'reference_near': 1., 'predicted_far': 1.}),
}


def weighted_scores(indexes, cohort, weights):
    return {key: tuple(sum(weight * indexes[arm][key][mode] for arm, weight in weights.items())
                       for mode in (0, 1)) for key in cohort}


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
    if arm.startswith('contrast_'):
        assert all(isfinite(row['source_event_contrast_loss']) for row in updates)
        assert any(row['source_event_pixels'] > 0 and row['source_event_contrast_loss'] > 0 for row in updates)
    print(arm, 'reload verified', flush=True)


def verify_design(root, study, configs, updates):
    factors = {'queries': {'dsec_span_queries', 'train_reference_gauge'},
               'feedback': {'head'}, 'contrast': {'source_event_contrast'}}
    allowed_changes = {'out'} | factors[study]
    shared = None
    result = {}
    if study == 'queries':
        manifest_path = root / 'query_pairs.json'
        manifest = read(manifest_path)
        assert manifest['split'] == 'train' and manifest['event_window_us'] == 50000
        cohorts = manifest['sequences']
        assert not set(cohorts) & set(manifest['excluded_sequences'])
        result['query_manifest_sha256'] = digest(manifest_path)
        result['manifest_anchors'] = sum(len(scene['anchors']) for scene in cohorts.values())
    audit = {}
    for label, config in configs.items():
        rows = updates[label]
        assert config['geometry'] == 'predicted' and config['known_source_intrinsics']
        assert config['validation_only'] and config['image_size'] == 504 and config['steps'] == 12000
        settings = {name: value for name, value in config.items() if name not in allowed_changes}
        if shared is None:
            shared = settings
        assert settings == shared, f'{label}: settings beyond the declared intervention changed'
        train, val = set(config['train']), set(config['val'])
        assert train.isdisjoint(val)
        if study == 'queries':
            camera, query = label.split('_')
            assert config['head'] == 'ray_joint' and config['dsec_span_queries'] == query
            assert config['train_reference_gauge'] == (camera == 'reference')
            assert config['dsec_span_replace'] and config['dsec_span_sources'] == 'varying'
            assert digest(Path(config['dsec_span_training'])) == result['query_manifest_sha256']
            seen = set()
            replacements = 0
            for row in rows:
                if camera == 'reference':
                    gauge = row['training_camera_gauge']
                    assert isfinite(gauge) and gauge > 0
                else:
                    assert 'training_camera_gauge' not in row
                sequence = row['sequence']
                if not sequence.startswith('DSEC-span/'):
                    assert sequence in train and 'target' not in row and 'sources' not in row
                    continue
                name, frame = sequence.removeprefix('DSEC-span/'), row['frame']
                assert name in train
                pair = cohorts[name]['anchors'][str(frame)]['query_pair']
                assert 0 < pair['near'] < pair['source'] and 0 < pair['far'] < pair['source']
                assert pair['near'] != pair['far'] and pair['near_degrees'] < pair['far_degrees']
                assert row['sources'] == [frame, frame + pair['source']] and row['target'] == frame + pair[query]
                seen.add((name, frame))
                replacements += 1
            assert replacements > 0
            audit[label] = dict(updates=len(rows), paired_updates=replacements, distinct_anchors=len(seen))
        elif study == 'feedback':
            expected = 'ray_joint_feedback' if label == 'feedback' else 'ray_joint_feedback_spatial'
            assert config['head'] == expected and not config.get('dsec_span_training')
            assert all(row['sequence'] in train for row in rows)
            coverages = [row['feedback_coverage'] for row in rows]
            assert all(0 <= value <= 1 for value in coverages) and max(coverages) > 0
            audit[label] = dict(updates=len(rows), mean_feedback_coverage=fmean(coverages))
        else:
            assert config['head'] == 'ray_joint' and config['source_event_contrast'] == label.removeprefix('contrast_')
            assert all(row['sequence'] in train and isfinite(row['source_event_contrast_loss']) for row in rows)
            pixels = [row['source_event_pixels'] for row in rows]
            assert max(pixels) > 0
            audit[label] = dict(updates=len(rows), observed_updates=sum(value > 0 for value in pixels),
                                mean_supported_pixels=fmean(pixels))
    return result | {'arms': audit}


def summarize(root, study):
    labels = LABELS[study]
    validation_keys = wide_keys = schedule = None
    training = {}
    configs = {}
    contrast_roster = None
    raster_targets = {}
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
            configs[label] = read(arm / 'config.json')
        training[label] = updates
        weight_hash = digest(arm / 'step_012000.pt')
        assert wide_report['weights_sha256'] == weight_hash
        row = {'weight_sha256': weight_hash, 'seconds': updates[-1]['elapsed_seconds']}
        if study == 'contrast' and label != 'supervised':
            real = keys(short, tuple(f'matched_{field}' for field in EVENT_OBSERVATION_FIELDS))
            zero = keys(short, tuple(f'zero_{field}' for field in EVENT_OBSERVATION_FIELDS))
            if contrast_roster is None:
                contrast_roster = real
            assert contrast_roster == real == zero and all(isinstance(h, str) and len(h) == 64 for _, _, h in real)
            for key, window in zip(short_indexes[label], short, strict=True):
                modes = {mode: dict(psnr=window[f'{mode}_psnr']) for mode in ('matched', 'zero')}
                target = verify_rasters(arm, window, modes, (480, 640))
                assert raster_targets.setdefault(('short', key), target) == target
            for key, window in zip(wide_indexes[label], wide, strict=True):
                target = verify_rasters(arm, window, window['scores'], (480, 640))
                assert raster_targets.setdefault(('wide', key), target) == target
            row['validation_rasters'] = {'directory': str(arm), 'short': len(short), 'wide': len(wide)}
        for domain in ('dsec', 'eventscape'):
            windows = [r for r in short if r['sequence'].startswith('Town') == (domain == 'eventscape')]
            assert len(windows) == (27 if domain == 'dsec' else 117), keys(short[:4], ('sequence',))
            row[domain] = {k: fmean(r[k] for r in windows) for k in
                           ('matched_psnr', 'matched_ssim', 'matched_lpips_vgg', 'matched_lpips_alex',
                            'zero_psnr', 'zero_ssim', 'zero_lpips_vgg', 'zero_lpips_alex')}
            for stat in ('matched_source_depth_absrel', 'matched_source_depth_metric_absrel'):
                row[domain][stat] = fmean(r[stat] for r in windows if stat in r)
            if study == 'contrast' and label != 'supervised':
                valid = [r for r in windows if r['matched_source_event_pixels'] > 0]
                row[domain]['source_event_contrast'] = dict(windows=len(valid), **{
                    mode: fmean(r[f'{mode}_source_event_contrast_loss'] for r in valid)
                    for mode in ('matched', 'zero')})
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
    design = verify_design(root, study, configs, training)
    if study == 'queries':
        for view in ('near', 'far'):
            assert keys(training[f'predicted_{view}'], ('target',)) == keys(training[f'reference_{view}'], ('target',))
        assert keys(training['predicted_near'], ('target',)) != keys(training['predicted_far'], ('target',))
    if study == 'contrast':
        assert keys(training['contrast_control'], EVENT_OBSERVATION_FIELDS) == keys(
            training['contrast_normalized'], EVENT_OBSERVATION_FIELDS)
    groups = {'dsec': 'matched_psnr', 'eventscape': 'matched_psnr', 'wide': 'psnr', 'extrapolation': 'psnr'}

    def delta(first, second):
        return {name: summary[first][name][key] - summary[second][name][key] for name, key in groups.items()}

    contrasts = {
        'queries': {'query_with_predicted': ('predicted_far', 'predicted_near'),
                    'query_with_reference': ('reference_far', 'reference_near'),
                    'gauge_with_near': ('reference_near', 'predicted_near'),
                    'gauge_with_far': ('reference_far', 'predicted_far')},
        'feedback': {'cross_view_vs_spatial': ('feedback', 'spatial_control')},
        'contrast': {'normalized_vs_control': ('contrast_normalized', 'contrast_control')},
    }[study]
    effects = {name: delta(*arms) for name, arms in contrasts.items()}
    baseline_deltas = {arm: delta(arm, 'supervised') for arm in labels}
    eligible = [arm for arm, changes in baseline_deltas.items()
                if min(changes.values()) >= -.02 and max(changes[key] for key in ('dsec', 'eventscape', 'wide')) >= .05]
    if study != 'queries':
        effect = next(iter(contrasts))
        experimental_arm, _ = contrasts[effect]
        eligible = [arm for arm in eligible if arm == experimental_arm and min(effects[effect].values()) >= -.02]
    selected = max(eligible, key=lambda arm: fmean(baseline_deltas[arm][key] for key in ('dsec', 'eventscape', 'wide')),
                   default=None)
    temporary = root / f'{study}.tmp'
    short_domains = {name: {key for key in short_indexes['supervised'] if key[0].startswith('Town') == (name == 'eventscape')}
                     for name in ('dsec', 'eventscape')}
    wide_domains = {'wide': expected_queries, 'extrapolation': {key for key in expected_queries if key[-1] == 60}}
    for offset in sorted(set(manifest['target_offsets']) - {60}):
        wide_domains[f'interpolation_{offset}'] = {key for key in expected_queries if key[-1] == offset}
    comparisons = contrasts | {f'{arm}_vs_supervised': (arm, 'supervised') for arm in labels}
    paired = {}
    for name, (candidate, reference) in comparisons.items():
        paired[name] = dict(candidate=candidate, reference=reference)
        for indexes, cohorts in ((short_indexes, short_domains), (wide_indexes, wide_domains)):
            for domain, cohort in cohorts.items():
                paired[name][domain] = compare(indexes[candidate], indexes[reference], cohort, include_input_intervals=True)
    factorial = {}
    if study == 'queries':
        for name, (candidate, reference) in FACTORIAL_CONTRASTS.items():
            factorial[name] = dict(candidate_weights=candidate, reference_weights=reference)
            for indexes, cohorts in ((short_indexes, short_domains), (wide_indexes, wide_domains)):
                for domain, cohort in cohorts.items():
                    factorial[name][domain] = compare(weighted_scores(indexes, cohort, candidate),
                                                       weighted_scores(indexes, cohort, reference), cohort,
                                                       include_input_intervals=True)
    report = dict(arms=summary, effects_db=effects, deltas_from_supervised_db=baseline_deltas, selected=selected,
                  camera_manifest_sha256=camera_hash, training_design=design,
                  paired_psnr=dict(bootstrap_unit='sequence', draws=10000, seed=1203, comparisons=paired))
    if factorial:
        report['paired_psnr']['factorial_contrasts'] = factorial
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(root / f'{study}.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=(*LABELS, 'reload'))
    parser.add_argument('root', type=Path)
    parser.add_argument('arm', nargs='?')
    args = parser.parse_args()
    if args.study == 'reload':
        reload(args.root, args.arm)
    else:
        summarize(args.root, args.study)
