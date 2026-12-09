"""Audit 504 ray heads on the registered IncEventGS prefixes and future queries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from archive_nvs_504 import copy_run, write_json
from audit_inceventgs_orientation_gauge import CLIPS as VALIDATION_CLIPS
from audit_nvs_504 import digest, read
from audit_nvs_pixel_attributes import WORK as PIXEL_WORK
from audit_pixel_inceventgs_pair import CLIPS as HOLDOUT_CLIPS, KEYS
from audit_ray_heads import WORK
from evaluate_inceventgs_pair import orientation_similarity, query_in_method_frame


ARMS = ('gray', 'supervised')
QUERY_FIELDS = ('frame_id', 'relative_time_seconds', 'query_c2w')
PREFIX_FIELDS = (*KEYS, 'fit_event_count_on_disk', 'fit_seconds', 'inc_commit', 'inc_seed',
                 'source_poses_reference', 'direct_metrics', 'log_affine_metrics')
MODES = ('direct', 'log_affine')
GAUGE = '_orientation_gauge'


def locked_prefix(clip, split):
    baseline = read(PIXEL_WORK / f'inceventgs_gauge_{split}' / f'{clip}.json')
    prefix = len(baseline['fit_frames'])
    run = WORK.parent / 'inceventgs' / f'{clip}_holdout{prefix}'
    source = run.parent / clip
    fitted = read(run / 'fit_input/export.json')
    assert fitted['source_export_sha256'] == digest(source / 'export.json')
    assert fitted['frame_ids'] == baseline['fit_frames']
    stream = run / 'fit_input/event_threshold_0.1/gray_events_data.npy'
    assert digest(stream) == baseline['fit_event_sha256']
    events = np.load(stream, mmap_mode='r', allow_pickle=False)
    times = np.loadtxt(source / 'poses_ts.txt')
    boundaries = np.searchsorted(events[:, 2].astype(np.float32), times[:prefix].astype(np.float32))
    counts = np.diff(boundaries)
    assert len(counts) == baseline['input_intervals'] and np.all(counts > 0)
    assert boundaries[0] == 0 and boundaries[-1] == len(events) == baseline['fit_event_count']
    assert events[-1, 2] < times[prefix - 1]
    assert len(baseline['results']) == 4
    assert np.array_equal(times[prefix:], [r['relative_time_seconds'] for r in baseline['results']])
    assert digest(run / 'clip_config.yaml') == baseline['inc_config_sha256']
    weights = run / 'event_only/scene.pt'
    assert digest(weights) == baseline['inc_checkpoint_sha256']
    state = torch.load(weights, map_location='cpu', weights_only=True)
    assert state['config_sha256'] == baseline['inc_config_sha256']
    assert state['optimization_seconds'] == baseline['metrics']['inceventgs']['seconds']
    assert state['upstream_commit'] == baseline['inc_commit'] and state['seed'] == baseline['inc_seed']
    assert state['frames'] == list(range(1, prefix))
    assert np.allclose(state['timestamps'], times[1:prefix], atol=.0002, rtol=0)
    payload = Path(baseline['float_renders']['path'])
    assert digest(payload) == baseline['float_renders']['sha256']
    with np.load(payload, allow_pickle=False) as arrays:
        target = arrays['target']
    return baseline, counts.tolist(), target


def method_scores(report, method):
    qualified = method + GAUGE
    metrics = report['metrics'][qualified]
    reference = np.asarray(report['source_poses_reference'])
    queries = np.asarray([row['query_c2w'] for row in report['results']])
    if method == 'epf_zero':
        real = report['metrics']['epf' + GAUGE]
        scale, rotation, shift = (real['source_scale'], real['source_rotation'], real['source_translation'])
    else:
        predicted = np.asarray(metrics['source_pose_prediction'])
        scale, rotation, shift, errors = orientation_similarity(predicted, reference)
        assert abs(float(np.sqrt(np.mean(errors ** 2))) - metrics['ate_m']) < 1e-6
    for key, value in (('source_scale', scale), ('source_rotation', rotation), ('source_translation', shift)):
        np.testing.assert_allclose(metrics[key], value, atol=1e-7)
    expected = query_in_method_frame(queries, np.asarray(rotation), np.asarray(shift), scale)
    observed = [row['scores'][qualified]['query_in_model_frame'] for row in report['results']]
    np.testing.assert_allclose(expected, observed, atol=1e-7)
    return {key: metrics[key] for key in ('metrics', 'seconds', 'brightness', 'ate_m')}


def orientation_fit_available(baseline):
    try:
        orientation_similarity(np.asarray(baseline['metrics']['inceventgs']['source_pose_prediction']),
                               np.asarray(baseline['source_poses_reference']))
    except ValueError as error:
        if str(error) != 'Could not fit a positive scale with the source camera orientation gauge':
            raise
        return False
    return True


def audit(split, clip=None, preflight=False):
    names = VALIDATION_CLIPS if split == 'validation' else HOLDOUT_CLIPS
    if clip is not None:
        if clip not in names:
            raise ValueError(f'{clip} is outside the fixed {split} cohort')
        names = (clip,)
    gate = read(WORK / 'refine.json')
    hashes = {}
    for arm in ARMS:
        hashes[arm] = digest(WORK / f'{arm}_train/step_012000.pt')
        assert gate[arm]['selected'] and hashes[arm] == gate[arm]['sha256']
    scenes = {}
    for name in names:
        baseline, counts, target = locked_prefix(name, split)
        inc_valid = orientation_fit_available(baseline)
        assert inc_valid or (split == 'validation' and name == 'dsec_zurich_city_01_c_2')
        scene = {k: baseline[k] for k in PREFIX_FIELDS}
        scene.update(event_counts_per_interval=counts,
                     inceventgs_orientation_gauge=('valid' if inc_valid else 'no positive source scale'),
                     inceventgs_optimization_seconds=baseline['metrics']['inceventgs']['seconds'],
                     target_gray_sha256=[sha256(image.tobytes()).hexdigest() for image in target],
                     queries=[{k: row[k] for k in QUERY_FIELDS} for row in baseline['results']])
        scenes[name] = scene
        if preflight:
            continue
        methods = {}
        raw_inc = None
        for arm in ARMS:
            path = WORK / f'inceventgs_{split}' / arm / f'{name}.json'
            report = read(path)
            assert report['epf_weights_sha256'] == hashes[arm]
            assert all(report[k] == baseline[k] for k in PREFIX_FIELDS)
            assert [{k: row[k] for k in QUERY_FIELDS} for row in report['results']] == scene['queries']
            raster = report['float_renders']
            payload = path.with_suffix('.npz')
            assert payload.resolve() == Path(raster['path']).resolve() and digest(payload) == raster['sha256']
            with np.load(payload, allow_pickle=False) as arrays:
                assert np.array_equal(arrays['target'], target)
                comparisons = [('epf', arm), ('epf_zero', f'{arm} zero')]
                if inc_valid:
                    comparisons.insert(0, ('inceventgs', 'IncEventGS'))
                else:
                    assert 'inceventgs' + GAUGE not in report['metrics']
                    assert report['metrics']['inceventgs']['seconds'] == scene['inceventgs_optimization_seconds']
                for method, label in comparisons:
                    qualified = method + GAUGE
                    predicted = arrays[qualified]
                    expected = [row['scores'][qualified]['direct']['psnr'] for row in report['results']]
                    mse = np.square(predicted - target.astype(np.float32) / 255).mean(axis=(1, 2))
                    np.testing.assert_allclose(-10 * np.log10(np.maximum(mse, 1e-12)), expected, atol=.002, rtol=0)
                    metrics = method_scores(report, method)
                    if label == 'IncEventGS':
                        assert metrics['seconds'] == baseline['metrics']['inceventgs']['seconds']
                        if raw_inc is not None:
                            np.testing.assert_allclose(raw_inc, predicted, atol=1e-5, rtol=0)
                        raw_inc = predicted
                    methods[label] = metrics
            scene.setdefault('renders', {})[arm] = {
                'json_sha256': digest(path), 'npz': raster, 'preview_sha256': digest(path.with_suffix('.png')),
            }
        scene['methods'] = methods
    domains, common_counts = {}, {}
    if not preflight:
        shared = [scene for scene in scenes.values() if 'IncEventGS' in scene['methods']]
        for domain in sorted({scene['dataset'] for scene in shared}):
            group = [scene['methods'] for scene in shared if scene['dataset'] == domain]
            common_counts[domain] = sum(len(scene['queries']) for scene in shared if scene['dataset'] == domain)
            domains[domain] = {
                mode: {label: {key: fmean(row[label]['metrics'][mode][key] for row in group)
                               for key in metrics['metrics'][mode]}
                       for label, metrics in group[0].items()}
                for mode in MODES
            }
    return dict(split=split, epf_weights_sha256=hashes, scenes=scenes, domains=domains,
                shared_orientation_query_counts=common_counts,
                timing=dict(epf='synchronized forward, after event voxelization and GPU transfer',
                            inceventgs='per-scene tracking and optimization, before checkpoint export',
                            excluded='query rendering and scoring for both methods'))


def archive(output):
    reports = {split: audit(split) for split in ('validation', 'holdout')}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'archive'
        stage.mkdir()
        for split, report in reports.items():
            write_json(stage / f'{split}.json', report)
            folder = stage / split
            folder.mkdir()
            for arm in ARMS:
                copy_run(folder, arm, WORK / f'inceventgs_{split}')
        files = sorted(path for path in stage.rglob('*') if path.is_file())
        (stage / 'archive.sha256').write_text(
            ''.join(f'{digest(path)}  {path.relative_to(stage)}\n' for path in files))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', nargs='?', choices=('validation', 'holdout'))
    parser.add_argument('--clip', help='Audit a single registered clip as its pair completes')
    parser.add_argument('--preflight', action='store_true', help='Verify the inputs before GPU renders are available')
    parser.add_argument('--archive', type=Path, help='Audit and archive both completed cohorts')
    args = parser.parse_args()
    if args.archive is not None:
        if args.split or args.clip or args.preflight:
            parser.error('The full archive requires both completed cohorts')
        archive(args.archive)
    else:
        if args.split is None:
            parser.error('Choose one cohort or request the full archive')
        print(json.dumps(audit(args.split, args.clip, args.preflight), indent=2, allow_nan=False))
