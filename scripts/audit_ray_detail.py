"""Compare the 504 detail decoder with the same-budget supervised ray head."""

import json
from math import log10
from pathlib import Path
from statistics import fmean

import torch

from audit_nvs_504 import METRICS, digest, read, scores
from audit_ray_heads import WORK
from audit_ray_resolution import GROUPS, schedule, short_queries
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames


def source_gray(rows, reference):
    result = {}
    counts = ('pixels', 'horizontal_pairs', 'vertical_pairs')
    for mode in ('matched', 'zero'):
        key = f'{mode}_source_raster'
        for identity, row in rows.items():
            assert all(row[key][field] == reference[identity][key][field] for field in counts)
        fields = (*counts, 'squared_error', 'horizontal_absolute_error', 'vertical_absolute_error')
        totals = {field: sum(sum(row[key][field]) for row in rows.values()) for field in fields}
        support = totals['horizontal_pairs'] + totals['vertical_pairs']
        result[mode] = {
            'source_pixels': totals['pixels'],
            'source_gradient_edges': support,
            'source_psnr_pooled': -10 * log10(max(totals['squared_error'] / totals['pixels'], 1e-12)),
            'source_gradient_mae': (totals['horizontal_absolute_error'] +
                                    totals['vertical_absolute_error']) / support,
        }
    return result


def audit():
    torch.set_num_threads(4)
    folders = [WORK / f'{method}_train' for method in ('supervised', 'detail')]
    base, detail = [read(path / 'config.json') for path in folders]
    assert {key for key in base.keys() | detail.keys() if base.get(key) != detail.get(key)} == {'head', 'out'}
    assert base['head'] == 'ray_joint' and detail['head'] == 'ray_joint_detail'
    assert base['validation_only'] and base['known_source_intrinsics'] and base['steps'] == 12000
    assert base['image_size'] == 504 and base['seed'] == 11
    inputs = [(WORK / f'{name}.inputs.sha256').read_text() for name in ('supervised', 'detail')]
    assert inputs[0] == inputs[1]
    for row in inputs[0].splitlines():
        expected, name = row.split(maxsplit=1)
        assert digest(Path(name)) == expected
    initial_base, initial_detail = [read(path / 'initial_parameters.json') for path in folders]
    assert initial_base == {k: v for k, v in initial_detail.items() if not k.startswith('gs_head.detail_radiance.')}
    assert read(folders[0] / 'scale_initialization.json') == read(folders[1] / 'scale_initialization.json')
    order = schedule(folders[0], partial=False)
    assert order == schedule(folders[1], partial=False)
    assert [step for step, _, _ in order] == list(range(1, 12001))
    geometry = torch.load(base['geometry_checkpoint'], map_location='cpu', weights_only=True)['model']
    summary, fixed, reference_short = {}, None, None
    for name, folder in zip(('supervised', 'detail'), folders, strict=True):
        weight = folder / 'step_012000.pt'
        ck = torch.load(weight, map_location='cpu', weights_only=True)
        assert ck['step'] == 12000 and ck['image_size'] == 504
        assert all(torch.equal(v, ck['model'][key]) for key, v in geometry.items())
        short, keys = short_queries(folder, 'val_012000.json', 144)
        assert all(r['matched_gaussian_count'] == r['zero_gaussian_count'] == 192000 for r in short.values())
        wide = read(folder / 'wide.json')
        assert wide['weights_sha256'] == digest(weight)
        by_query = {frames(r): r for r in wide['results']}
        assert len(by_query) == len(wide['results']) == 72
        identity = keys, by_query.keys(), wide['camera_manifest_sha256']
        if fixed is None:
            fixed = identity
            reference_short = short
        assert fixed == identity
        result = {'sha256': wide['weights_sha256']}
        for domain, count in (('dsec', 27), ('eventscape', 117)):
            group = {k: r for k, r in short.items() if k[0].startswith('Town') == (domain == 'eventscape')}
            assert len(group) == count
            result[domain] = scores(group)
            result[domain]['source_gray'] = source_gray(group, reference_short)
        for label, offset in (('wide', None), ('60', 60)):
            group = [r for key, r in by_query.items() if offset is None or key[-1] == offset]
            assert len(group) == (72 if offset is None else 18)
            result[label] = {mode: {metric: fmean(r['scores'][field][metric] for r in group) for metric in METRICS}
                             for mode, field in (('matched', 'epf_predicted'), ('zero', 'epf_zero'))}
        summary[name] = result
    delta = {group: summary['detail'][group]['matched']['psnr'] - summary['supervised'][group]['matched']['psnr']
             for group in GROUPS}
    selected = min(delta.values()) >= -SHORT_PSNR_TOLERANCE and max(delta[k] for k in GROUPS[:3]) >= WIDE_PSNR_MIN_GAIN
    return dict(arms=summary, delta_db=delta, selected=selected,
                camera_manifest_sha256=fixed[-1], inputs_sha256=inputs[0].splitlines())


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
