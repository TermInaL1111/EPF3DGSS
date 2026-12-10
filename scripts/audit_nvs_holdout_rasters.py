"""Verify held-out raster archives against the paired score records."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import ROOT, digest, index, read, scores
from summarize_depth_gauge import frames
from summarize_ray_holdout import aggregate_short_scores


def verify_rasters(folder, row, mode_scores, shape, perceptual=None):
    item = row['query_rasters']
    path = folder / item['file']
    assert path.parent.parent == folder and digest(path) == item['sha256']
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {'target', *mode_scores}
        target = archive['target']
        assert target.dtype == np.float32 and target.shape == shape and np.isfinite(target).all()
        target_hash = sha256(target.tobytes()).hexdigest()
        for mode, metrics in mode_scores.items():
            image = archive[mode]
            assert image.dtype == target.dtype and image.shape == target.shape and np.isfinite(image).all()
            mse = np.square(image - target).mean()
            assert abs(-10 * np.log10(max(mse, 1e-12)) - metrics['psnr']) < .002, path
            if perceptual is not None:
                import torch
                from image_metrics import gray_metrics

                prediction, reference = (torch.from_numpy(x)[None] for x in (image, target))
                _, ssim = gray_metrics(prediction, reference)
                calculated = {'ssim': float(ssim[0]), **perceptual(prediction, reference)}
                for metric, value in calculated.items():
                    assert abs(value - metrics[metric]) < .002, (path, mode, metric, value, metrics[metric])
    return target_hash


def audit(replay, work, control, candidate, wide_only=False, in_place=False, perceptual=None, control_work=None):
    arms = (control, candidate)
    roster = ROOT.parent / 'dsec_wide_nvs/cameras.json'
    manifest = read(roster)
    thun = manifest['sequences']['thun_00_a']
    assert not thun['used_as_validation']
    expected = {
        ('thun_00_a', (window['frames'][0], window['frames'][50]), window['frames'][offset], offset)
        for window in thun['windows'] for offset in manifest['target_offsets']
    }
    assert len(expected) == 12
    targets = {}
    result = {'camera_manifest_sha256': digest(roster), 'arms': {}}
    for arm in arms:
        arm_work = control_work if arm == control and control_work is not None else work
        original = arm_work / f'{arm}_holdout'
        folder = original if in_place else replay / arm
        train_dir = arm_work / f'{arm}_train'
        training = read(train_dir / 'config.json')
        weight = train_dir / f"step_{training['steps']:06d}.pt"
        assert all('thun_00_a' not in training[split] for split in ('train', 'val'))
        summary = {'weight_sha256': digest(weight)}
        if not wide_only:
            assert Path(read(folder/'config.json')['init_head']) == weight
            for domain, count in (('dsec', 21), ('eventscape', 463)):
                name = f'val_test_{domain}.json'
                a = index(read(original/name), count)
                b = index(read(folder/name), count)
                assert a.keys() == b.keys()
                for key, row in b.items():
                    for kind in ('matched', 'zero'):
                        for metric in ('psnr', 'ssim', 'lpips_vgg'):
                            assert abs(row[f'{kind}_{metric}'] - a[key][f'{kind}_{metric}']) < .002
                    mode_scores = {mode: {key: row[f'{mode}_{key}']
                                          for key in ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')}
                                   for mode in ('matched', 'zero')}
                    shape = (480, 640) if domain == 'dsec' else (256, 512)
                    target = verify_rasters(folder, row, mode_scores, shape, perceptual)
                    assert targets.setdefault((domain, key), target) == target
                domain_scores = scores(b)
                if perceptual is not None:
                    for kind, means in domain_scores.items():
                        means['lpips_alex'] = fmean(row[f'{kind}_lpips_alex'] for row in b.values())
                summary[domain] = dict(queries=count, scores=domain_scores)
            if perceptual is not None:
                summary['short_aggregates'] = aggregate_short_scores(summary)
        wide = read(folder/'thun.json')
        assert wide['camera_manifest_sha256'] == result['camera_manifest_sha256']
        assert wide['weights_sha256'] == summary['weight_sha256']
        rows = {frames(row): row for row in wide['results']}
        assert rows.keys() == expected and len(wide['results']) == len(expected)
        for key, row in rows.items():
            target = verify_rasters(folder, row, row['scores'], (480, 640), perceptual)
            assert targets.setdefault(('thun', key), target) == target
        summary['thun'] = wide['metrics']
        wide_metrics = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex') if perceptual is not None else ('psnr', 'ssim', 'lpips_vgg')
        summary['thun_extrapolation'] = {
            mode: {metric: fmean(row['scores'][mode][metric] for key, row in rows.items() if key[-1] > 50)
                   for metric in wide_metrics}
            for mode in ('epf_predicted', 'epf_zero')
        }
        result['arms'][arm] = summary
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('control')
    parser.add_argument('candidate')
    parser.add_argument('--wide-only', action='store_true')
    parser.add_argument('--in-place', action='store_true',
                        help='Audit rasters saved during the initial holdout in WORK/ARM_holdout')
    parser.add_argument('--control-work', type=Path, help='Read the control checkpoint and original archive from this work root')
    parser.add_argument('--cpu-perceptual', action='store_true',
                        help='Also recompute SSIM and both LPIPS backbones from the float rasters on CPU')
    args = parser.parse_args()
    perceptual = None
    if args.cpu_perceptual:
        from contextlib import redirect_stdout
        import sys
        import torch
        from image_metrics import PerceptualMetrics

        torch.set_num_threads(4)
        with redirect_stdout(sys.stderr):
            perceptual = PerceptualMetrics('cpu')
    report = audit(args.replay, args.work, args.control, args.candidate, args.wide_only, args.in_place,
                   perceptual, control_work=args.control_work)
    print(json.dumps(report, indent=2, allow_nan=False))
