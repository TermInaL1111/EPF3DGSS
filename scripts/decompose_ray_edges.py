"""Decompose paired changes in signed edge response into magnitude and orientation."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_ray_edge_support import gradients, target_edges


def measure(folder, record):
    group = record['group']
    name = record['sequence'].replace('/', '_')
    first = record['sources'][0]
    if group == 'zurich_wide':
        path = folder / 'rasters_wide' / f"{name}__{first:06}__{record['target_frame']:06}.npz"
        key = 'epf_predicted' if record['mode'] == 'matched' else 'epf_zero'
    else:
        path = folder / 'rasters_000000' / f'{name}__{first:06}.npz'
        key = record['mode']
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != record['raster_sha256']:
            raise ValueError(f'Unexpected raster: {path}')
    with np.load(path, allow_pickle=False) as data:
        y, x, tx, ty, strength = target_edges(data['target'])
        gx, gy = gradients(data[key])
        px, py = gx[y, x], gy[y, x]
        joint = (np.hypot(px, py) * strength).sum(dtype=np.float64)
        positive_dot = np.maximum(px * tx + py * ty, 0).sum(dtype=np.float64)
        magnitude = joint / np.square(strength).sum(dtype=np.float64)
        cosine = positive_dot / joint if joint else 0.
    if not np.isclose(magnitude * cosine, record['same_pixel'], rtol=1e-6, atol=1e-9):
        raise ValueError(f'Edge response differs at {path}')
    return magnitude, cosine


def audit(archive, folder):
    original = json.loads(archive.read_bytes())['rows']
    paired = []
    for a, b in zip(original['control'], original['color_edge'], strict=True):
        identity = ('sequence', 'sources', 'target_frame', 'group', 'mode', 'extrapolation', 'target_sha256')
        if any(a[k] != b[k] for k in identity):
            raise ValueError('Different query or target in matched validation')
        m0, c0 = measure(folder/'control', a)
        m1, c1 = measure(folder/'color_edge', b)
        # Symmetric product difference, computed separately for each query.
        dm = (m1 - m0) * (c0 + c1) / 2
        dc = (c1 - c0) * (m0 + m1) / 2
        delta = b['same_pixel'] - a['same_pixel']
        if abs(dm + dc - delta) > 1e-7:
            raise ValueError('Magnitude and orientation do not reconstruct signed response')
        paired.append({**{k: a[k] for k in identity}, 'magnitude_change': dm,
                       'orientation_change': dc, 'response_change': delta})
    summary = {}
    for group in ('dsec','eventscape','zurich_wide','zurich_extrap'):
        summary[group] = {}
        for mode in ('matched','zero'):
            rows = [r for r in paired if r['mode'] == mode and
                    (r['extrapolation'] if group == 'zurich_extrap' else r['group'] == group)]
            summary[group][mode] = {k: fmean(r[k] for r in rows)
                                    for k in ('magnitude_change','orientation_change','response_change')}
    return dict(summary=summary, rows=paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('rasters', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.archive, args.rasters), indent=2, allow_nan=False)+'\n')
