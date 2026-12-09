"""Measure signed edge strength on fixed target gradients and nearby pixels."""

import argparse
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean

import numpy as np


RADIUS = 2
ARMS = ('gray', 'supervised')
MODES = ('matched', 'aligned_source_color', 'half_axes', 'source_0', 'source_1', 'zero')


def gradients(image):
    horizontal = (image[1:-1, 2:] - image[1:-1, :-2]) * .5
    vertical = (image[2:, 1:-1] - image[:-2, 1:-1]) * .5
    return horizontal, vertical


def target_edges(target):
    gx, gy = gradients(target)
    interior = (slice(RADIUS, -RADIUS), slice(RADIUS, -RADIUS))
    magnitude = np.hypot(gx[interior], gy[interior])
    positive = magnitude[magnitude > 0]
    if not positive.size:
        raise ValueError('Target raster has no nonzero interior gradients')
    cutoff = np.quantile(positive, .9)
    y, x = np.nonzero(magnitude >= cutoff)
    strength = magnitude[y, x]
    y, x = y + RADIUS, x + RADIUS
    return y, x, gx[y, x], gy[y, x], strength


def compare(image, edges):
    y, x, tx, ty, strength = edges
    gx, gy = gradients(image)
    same_pixel = np.maximum(gx[y, x] * tx + gy[y, x] * ty, 0)
    nearby = same_pixel.copy()
    for dy, dx in product(range(-RADIUS, RADIUS + 1), repeat=2):
        if dx or dy:
            np.maximum(nearby, gx[y + dy, x + dx] * tx + gy[y + dy, x + dx] * ty, out=nearby)
    normalizer = float(np.square(strength).sum(dtype=np.float64))
    return dict(same_pixel=float(same_pixel.sum(dtype=np.float64)) / normalizer,
                within_two_pixels=float(nearby.sum(dtype=np.float64)) / normalizer)


def audit(work):
    results, targets = {}, {}
    for arm in ARMS:
        results[arm] = {}
        for pose in ('predicted', 'reference'):
            folder = work / 'attribute_validation' / arm / pose
            report = json.loads((folder / 'val_000000.json').read_bytes())
            rows = []
            seen = set()
            for row in report:
                key = row['sequence'], row['frame']
                if key in seen:
                    raise ValueError(f'Repeated window {key}')
                seen.add(key)
                item = row['query_rasters']
                path = folder / item['file']
                with path.open('rb') as stream:
                    if file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                        raise ValueError(f'Raster hash changed for {path}')
                with np.load(path, allow_pickle=False) as arrays:
                    target = arrays['target']
                    target_hash = sha256(target.tobytes()).hexdigest()
                    if target.shape != (480, 640) or target_hash != targets.setdefault(key, target_hash):
                        raise ValueError(f'Target raster differs for {key}')
                    edges = target_edges(target)
                    methods = {name: compare(arrays[name], edges) for name in MODES}
                rows.append(dict(sequence=key[0], frame=key[1], edge_pixels=len(edges[0]),
                                 raster_sha256=item['sha256'], methods=methods))
            if len(seen) != 144 or seen != targets.keys():
                raise ValueError(f'Unexpected fixed validation cohort for {arm}/{pose}')
            domains = {}
            for domain, count in (('dsec', 27), ('eventscape', 117)):
                group = [r for r in rows if r['sequence'].startswith('Town') == (domain == 'eventscape')]
                if len(group) != count:
                    raise ValueError(f'Unexpected window count for {domain}')
                domains[domain] = {name: {stat: fmean(r['methods'][name][stat] for r in group)
                                          for stat in ('same_pixel', 'within_two_pixels')} for name in MODES}
            results[arm][pose] = dict(window_equal=domains, rows=rows)
    return dict(split='fixed_validation', target_mask='top decile of nonzero central gradient magnitudes',
                normalization='sum of squared target gradient magnitude',
                score='positive signed gradient projection, with same pixel or local maximum',
                local_offset='at most two pixels per axis', results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = audit(args.work)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
