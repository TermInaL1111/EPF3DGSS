"""Measure grayscale and edge reproduction on paired fixed validation queries."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_ray_edge_support import compare, target_edges


def audit(root, front_color=False):
    reports = {}
    parent = root / 'ray_heads_1208'
    reports['supervised'] = (parent / 'attribute_validation/supervised/predicted/val_000000.json',
                             parent / 'layer_swap_validation/wide.json')
    for arm in ('spatial_control', 'feedback'):
        folder = root / 'ray_research_504_1209/edge_validation' / arm
        reports[arm] = (folder / 'val_000000.json', folder / 'wide.json')

    if front_color:
        work = root / 'ray_front_color_1210'
        reports = {}
        for arm in ('control', 'color_edge'):
            folder = work / 'edge_validation' / arm
            reports[arm] = folder / 'val_000000.json', folder / 'wide.json'
            checkpoint = work / f'{arm}_train/step_020000.pt'
            config = json.loads((folder / 'config.json').read_text())
            if Path(config['init_head']).resolve() != checkpoint.resolve():
                raise ValueError(f'Short replay weight mismatch for {arm}')
            with checkpoint.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != json.loads((folder / 'wide.json').read_text())['weights_sha256']:
                raise ValueError(f'Wide replay weight mismatch for {arm}')

    fixed = {}
    measurements = {}
    summaries = {}
    for arm, paths in reports.items():
        samples = []
        seen = set()
        for path in paths:
            data = json.loads(path.read_text())
            wide = isinstance(data, dict)
            for row in data['results'] if wide else data:
                key = (wide, row['sequence'], tuple(row['sources']), row['target'])
                if key in seen:
                    raise ValueError(f'Duplicate query {key}')
                seen.add(key)
                item = row['query_rasters']
                raster = path.parent / item['file']
                with raster.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                        raise ValueError(f'Raster changed: {raster}')
                with np.load(raster, allow_pickle=False) as arrays:
                    target = arrays['target']
                    digest = hashlib.sha256(target.tobytes()).hexdigest()
                    if digest != fixed.setdefault(key, digest) or target.shape != (480, 640):
                        raise ValueError(f'Target changed: {key}')
                    edges = target_edges(target)
                    group = 'zurich_wide' if wide else ('eventscape' if key[1].startswith('Town') else 'dsec')
                    target_span = np.diff(np.quantile(target, [.1, .9])).item()
                    for name in ('matched', 'zero'):
                        label = ('epf_predicted' if name == 'matched' else 'epf_zero') if wide else name
                        image = arrays[label]
                        span = np.diff(np.quantile(image, [.1, .9])).item()
                        if wide:
                            score = row['scores'][label]
                        else:
                            score = {k: row[f'{name}_{k}'] for k in ('psnr','ssim','lpips_vgg','lpips_alex')}
                        psnr = -10 * np.log10(np.mean((image.astype(np.float64) - target)**2))
                        if abs(psnr - score['psnr']) > .002:
                            raise ValueError(f'PSNR mismatch at {key}: {psnr} vs {score["psnr"]}')
                        samples.append(dict(psnr=float(psnr), ssim=score['ssim'], lpips_vgg=score['lpips_vgg'],
                                            lpips_alex=score['lpips_alex'], sequence=key[1], sources=key[2], target_frame=key[3],
                                            group=group, extrapolation=wide and key[3] > max(key[2]),
                                            mode=name, raster_sha256=item['sha256'], target_sha256=digest,
                                            mean_bias=float(image.mean(dtype=np.float64)-target.mean(dtype=np.float64)),
                                            span=span, target_span=target_span, **compare(image, edges)))
        if seen != fixed.keys():
            raise ValueError(f'Mismatched cohort in {arm}')
        measurements[arm] = samples
        summary = {}
        for group, count in [('dsec',27), ('eventscape',117), ('zurich_wide',72), ('zurich_extrap',18)]:
            summary[group] = {}
            for mode in ('matched','zero'):
                subset = [s for s in samples if s['mode'] == mode and
                          (s['extrapolation'] if group == 'zurich_extrap' else s['group'] == group)]
                if len(subset) != count:
                    raise ValueError(f'Unexpected cohort in {arm}/{group}')
                summary[group][mode] = {k: fmean(s[k] for s in subset) for k in
                                        ('mean_bias','span','target_span','same_pixel','within_two_pixels',
                                         'psnr','ssim','lpips_vgg','lpips_alex')}
        summaries[arm] = summary
    result = dict(split='fixed_validation', summaries=summaries, rows=measurements)
    if front_color:
        def gain(group, metric):
            return summaries['color_edge'][group]['matched'][metric] - summaries['control'][group]['matched'][metric]
        domains = ('dsec', 'eventscape')
        edges = [gain(group, 'same_pixel') for group in domains]
        checks = dict(short_and_extrap_psnr=all(gain(group,'psnr') >= 0 for group in (*domains,'zurich_extrap')),
                      short_lpips_vgg=any(gain(group,'lpips_vgg') < 0 for group in domains),
                      short_edge=min(edges) >= 0 and max(edges) > 0)
        result.update(gate=checks, passed=all(checks.values()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--front-color', action='store_true')
    args = parser.parse_args()
    result = audit(args.root, args.front_color)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
