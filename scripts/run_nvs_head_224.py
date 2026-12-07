"""Train a matched 224 pair for the selected 504 Gaussian head."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from archive_nvs_504 import write_json
from audit_nvs_504 import digest, index, read, scores
from audit_nvs_pixel_attributes import BASE, HEADS, ROOT, WORK as REFERENCE, audit, compare_geometry, verify_run


WORK = ROOT.parent / 'nvs_head_224_1207'
VALIDATION_FILES = {'pixel': 'validation_audit.json', 'sparse': 'sparse_validation_audit.json',
                    'appearance': 'appearance_validation_audit.json'}
ZURICH = tuple(f'zurich_city_01_{name}' for name in 'abcdef')


def selected_head():
    approved = []
    for candidate, filename in VALIDATION_FILES.items():
        report = read(REFERENCE / filename)
        if report['selected']:
            delta = [report['validation'][domain]['psnr_delta_db']['matched'] for domain in ('dsec', 'eventscape')]
            delta.append(report['wide_delta_db']['all']['epf_predicted'])
            approved.append((sum(delta) / len(delta), candidate))
    if approved:
        return max(approved)[1]
    return None


@contextmanager
def gpu_slot(gpu, spare=False):
    suffix = '-pixel-transfer' if spare else ''
    with (ROOT.parent / f'epf-gpu{gpu}{suffix}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))


def run_arm(arm, gpu, phase, appearance, spare=False):
    deps = Path('/data/userwj/projects/epf-deps')
    run = ROOT.parent
    args = [sys.executable, '-u']
    folder = WORK / f'{arm}_{phase}'
    final = WORK / f'{arm}_train/step_012000.pt'
    with gpu_slot(gpu, spare) as env:
        if phase in ('wide', 'thun'):
            folder = final.parent if phase == 'wide' else WORK / f'{arm}_holdout'
            sequences = ZURICH if phase == 'wide' else ('thun_00_a',)
            command = [
                *args, 'evaluate_dsec_wide_nvs.py', 'epf', env['EPF_DSEC'],
                run / 'dsec_wide_nvs/cameras.json', deps / 'fast-feature-fields', final, folder / f'{phase}.json',
                '--assets', env['EPF_ASSETS'], '--report-source-geometry', '--preview', folder / f'{phase}.png',
                '--sequences', *sequences,
            ]
            if phase == 'thun':
                command.extend(('--save-query-rasters', folder / 'rasters_thun'))
            subprocess.run(command, env=env, check=True)
            return
        init = final if phase == 'holdout' else BASE
        opts = ['--steps', '0']
        if phase in ('smoke', 'train'):
            steps, windows = ('24', '4') if phase == 'smoke' else ('12000', '144')
            opts = ['--steps', steps, '--val-limit', windows, '--save-every', '4000',
                    '--validation-only', '--mse-weight', '1']
            if appearance:
                opts.extend(('--source-raster-weight', '.5'))
        elif phase == 'replay':
            init = WORK / f'{arm}_smoke/step_000024.pt'
            opts.extend(('--val-limit', '4', '--validation-only'))
        elif phase == 'holdout':
            opts.append('--save-query-rasters')
        elif phase == 'transfer':
            init = REFERENCE / f'{arm}_train/step_012000.pt'
            opts.extend(('--val-limit', '144', '--validation-only'))
        geometry = run / 'eventscape_realm_20k/geometry/latest.pt'
        dsec = run / 'dsec_temporal_cameras'
        eventscape = run / 'eventscape_rgbd_cameras'
        manifests = [directory / f'{split}.json' for directory in (dsec, eventscape)
                     for split in ('train', 'val', 'test')]
        folder.with_suffix('.inputs.sha256').write_text(''.join(
            f'{digest(path)}  {path}\n' for path in (geometry, init, *manifests)))
        subprocess.run([
            *args, 'train_dsec_gaussians.py', env['EPF_DSEC'], env['EPF_ASSETS'], deps / 'fast-feature-fields',
            geometry, folder, '--eventscape-root', '/data/userwj/datasets/EventScape',
            '--eventscape-cameras', eventscape, '--dsec-temporal-cameras', dsec, '--head', HEADS[arm],
            '--geometry', 'predicted', '--known-source-intrinsics', '--target-offset', '4', '--image-size', '224',
            '--seed', '11', '--lpips', '--lr', '1e-4', '--init-head', init, '--report-source-depth', *opts,
        ], env=env, check=True)


def prepare_comparison(arms):
    for arm in arms:
        _, low, low_order, low_windows = verify_run(arm, 'train', 224, WORK)
        _, high, high_order, high_windows = verify_run(arm, 'train')
        high.pop('image_size')
        assert low == high and low_order == high_order and low_windows.keys() == high_windows.keys()
        suffix = f'{arm}_train.inputs.sha256'
        assert (WORK / suffix).read_bytes() == (REFERENCE / suffix).read_bytes()


def frozen_transfer(gpu, spare=False):
    WORK.mkdir(parents=True, exist_ok=True)
    scores_by_arm = {}
    results = read(REFERENCE / VALIDATION_FILES['pixel'])
    assert results['selected']
    for arm in ('control', 'pixel'):
        run_arm(arm, gpu, 'transfer', False, spare)
        checkpoint = REFERENCE / f'{arm}_train/step_012000.pt'
        assert digest(checkpoint) == results[arm]['sha256']
        low = WORK / f'{arm}_transfer/val_000000.json'
        high = REFERENCE / f'{arm}_train/val_012000.json'
        rows = {width: index(read(path), 144) for width, path in ((224, low), (504, high))}
        assert rows[224].keys() == rows[504].keys()
        for key in rows[224]:
            a, b = rows[224][key], rows[504][key]
            assert all(a[field] == b[field] for field in ('sources', 'target', 'matched_source_depth_pixels'))
        scores_by_arm[arm] = dict(checkpoint_sha256=digest(checkpoint),
                                  validation_sha256={224: digest(low), 504: digest(high)}, domains={})
        for domain in ('dsec', 'eventscape'):
            keys = [key for key in rows[224] if key[0].startswith('Town') == (domain == 'eventscape')]
            values = {width: scores({key: windows[key] for key in keys}) for width, windows in rows.items()}
            scores_by_arm[arm]['domains'][domain] = dict(queries=len(keys), scores=values)
    first, second = (index(read(WORK / f'{arm}_transfer/val_000000.json'), 144) for arm in ('control', 'pixel'))
    compare_geometry(first, second)
    write_json(WORK / 'frozen_transfer.json', scores_by_arm)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    candidate = selected_head()
    write_json(WORK / 'selection.json', {
        'candidate': candidate, 'criterion': 'Highest mean real-event validation PSNR gain across the two short cohorts and Zurich wide, among 504 candidates passing their registered gate',
        'validation_sha256': {arm: digest(REFERENCE / filename) for arm, filename in VALIDATION_FILES.items()},
    })
    if candidate is None:
        return
    appearance = candidate == 'appearance'
    arms = ('appearance_control' if appearance else 'control', candidate)

    def pair(phase):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(run_arm, arm, gpu, phase, appearance) for gpu, arm in enumerate(arms)]:
                future.result()

    pair('smoke')
    pair('replay')
    write_json(WORK / 'smoke_audit.json', audit('smoke', candidate, 224, WORK))
    pair('train')
    prepare_comparison(arms)
    pair('wide')
    validation = audit('train', candidate, 224, WORK)
    write_json(WORK / 'validation_audit.json', validation)
    high = read(REFERENCE / VALIDATION_FILES[candidate])
    write_json(WORK / 'resolution_comparison.json', {'candidate': candidate, '224': validation, '504': high})
    if validation['selected']:
        pair('holdout')
        pair('thun')
        write_json(WORK / 'holdout_audit.json', audit('holdout', candidate, 224, WORK))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-transfer', type=int, choices=(0, 1), metavar='GPU')
    parser.add_argument('--spare-slot', action='store_true')
    options = parser.parse_args()
    if options.frozen_transfer is None:
        main()
    else:
        frozen_transfer(options.frozen_transfer, options.spare_slot)
