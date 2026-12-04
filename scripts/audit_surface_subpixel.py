"""Check the zero-offset identity and compare unchanged 12k weights on validation."""
import json
import sys
from pathlib import Path

import torch

from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_gaussian_adapters import INITIALIZATION_TOLERANCE, means
from summarize_visibility_fusion import indexed, read_json
from voxel_gaussians import SubpixelGaussianCandidates


def synthetic():
    module = SubpixelGaussianCandidates(2, same_surface=True)
    color = torch.tensor([[[[0., 1.], [0., 1.]]]])
    dense = torch.cat((color, 1 - color), 1)
    depth = (2 + 18 * color)
    cameras = (torch.eye(3)[None, None], torch.eye(4)[None, None])
    feature, gray, xyz = module(dense, color, *cameras, depth)
    assert torch.equal(feature, dense) and torch.equal(gray, color) and not xyz.any()
    with torch.no_grad():
        module.heatmap.bias[5] = 2
    feature, gray, xyz = module(dense, color, *cameras, depth)
    assert torch.equal(feature, dense) and torch.equal(gray, color) and xyz[..., 0].max() > 0
    feature, gray, _ = module(dense, color, *cameras, depth.fill_(2))
    assert 0 < gray[0, 0, 0, 0] < .5 and torch.equal(feature[:, :1], gray)
    gray.sum().backward()
    assert torch.isfinite(module.heatmap.weight.grad).all() and module.heatmap.weight.grad.abs().sum() > 0


def audit(root):
    previous = Path('results/gaussian_adapters/validation_1203')
    frozen = root / 'frozen_validation'
    def short(path):
        return indexed(read_json(path), 'sequence', 'frame')
    initial = short(root / 'initial_validation/short/val_000000.json')
    baseline = short(previous / 'control_train/val_000000.json')
    arms = dict(control=previous / 'control_train', old=previous / 'subpixel_train', surface=frozen)
    short_rows = {name: short(path / ('short/val_000000.json' if name == 'surface' else 'val_012000.json'))
                  for name, path in arms.items()}
    for rows in (initial, *short_rows.values()):
        assert len(rows) == 144 and rows.keys() == baseline.keys()
        for key in rows:
            for cond in ('matched', 'zero'):
                count = cond + '_gaussian_count'
                assert rows[key][count] == baseline[key][count]
    errors = [(abs(row[c] - baseline[k][c]), k, c) for k, row in initial.items()
              for c in ('matched_psnr', 'zero_psnr')]
    peak = max(errors)
    metrics = {}
    selection = read_json(previous / 'selection.json')
    for name, path in arms.items():
        report = read_json(path / 'wide_validation.json')
        assert report['camera_manifest_sha256'] == selection['camera_sha256']
        wide = {(r['sequence'], tuple(r['sources']), r['target'], r['target_offset']): r['scores']
                for r in report['results']}
        if name == 'control':
            expected = wide.keys()
        assert len(wide) == len(report['results']) == 72 and wide.keys() == expected
        groups = {}
        for domain, n in [('dsec', 27), ('eventscape', 117)]:
            rows = [r for (s, _), r in short_rows[name].items() if s.startswith('Town') == (domain == 'eventscape')]
            assert len(rows) == n
            groups[domain] = means(rows, ('matched', 'zero'))
        for group, rows in [('wide', list(wide.values())), ('extrapolation', [v for k, v in wide.items() if k[-1] > 50])]:
            groups[group] = means(rows, ('epf_predicted', 'epf_zero'))
        metrics[name] = groups
    original, converted = [line.split()[0] for line in (frozen / 'weights.sha256').read_text().splitlines()]
    assert original == read_json(arms['old'] / 'wide_validation.json')['weights_sha256']
    assert converted == report['weights_sha256']
    deltas = {}
    for ref in ('old', 'control'):
        deltas[ref] = {}
        for group, values in metrics['surface'].items():
            cond = 'matched' if group in ('dsec', 'eventscape') else 'epf_predicted'
            deltas[ref][group] = values[cond]['psnr'] - metrics[ref][group][cond]['psnr']
    d = deltas['control']
    passes = (peak[0] <= INITIALIZATION_TOLERANCE and min(d['dsec'], d['eventscape']) >= -SHORT_PSNR_TOLERANCE
              and d['wide'] >= WIDE_PSNR_MIN_GAIN and d['extrapolation'] >= 0)
    return dict(initialization_max=peak, failures=sum(v > INITIALIZATION_TOLERANCE for v, _, _ in errors),
                frame778=[e for e in errors if e[1] == ('zurich_city_01_e', 778)],
                input_sha256=original, surface_sha256=converted, metrics=metrics, delta_psnr=deltas, passes=passes)


if __name__ == '__main__':
    synthetic()
    if len(sys.argv) > 1:
        print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
