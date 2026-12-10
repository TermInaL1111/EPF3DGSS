"""Compare query errors on identical pixels partitioned by the two alpha masks."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def query_key(row):
    return row['sequence'], tuple(row['sources']), row['target']


def verified_image(folder, item):
    path = folder/item['file']
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != item['sha256']:
            raise ValueError(f'Raster hash mismatch at {path}')
    return np.load(path, allow_pickle=False)


def partition(a, b, mode, scores):
    target = a['target'].astype(np.float64)
    errors = [(arr[mode].astype(np.float64)-target)**2 for arr in (a, b)]
    covered = [arr[f'{mode}_alpha'] >= .5 for arr in (a, b)]
    for error, mask, saved in zip(errors, covered, scores, strict=True):
        assert abs(-10*np.log10(error.mean()) - saved['psnr']) < .002
        assert abs((~mask).mean() - saved['low_fraction']) < 1e-6
        assert abs(error[mask].sum()/mask.size - saved['covered_mse']) < 1e-6
    regions = {}
    delta = errors[1] - errors[0]
    for label, mask in [('both', covered[0] & covered[1]), ('gained', ~covered[0] & covered[1]),
                        ('lost', covered[0] & ~covered[1]), ('neither', ~covered[0] & ~covered[1])]:
        regions[label] = dict(fraction=float(mask.mean()),
                              delta_mse_contribution=float(delta[mask].sum()/mask.size))
    if not np.isclose(sum(r['delta_mse_contribution'] for r in regions.values()), delta.mean(), atol=1e-12):
        raise ValueError('Error contributions do not reconstruct the full-frame difference')
    return regions


def audit(root):
    folders = [root/'coverage'/arm for arm in ('parent','far')]
    original = [root.parent/'ray_research_504_1209/spatial_control_train/wide.json',
                root/'spatial_far_train/wide.json']
    runs = []
    for folder, path in zip(folders, original, strict=True):
        report, saved = read(folder/'wide.json'), read(path)
        for key in ('weights_sha256','camera_manifest_sha256'):
            assert report[key] == saved[key]
        rows = {query_key(r): r for r in report['results']}
        assert len(rows) == len(report['results']) == len(saved['results']) == 72
        for old in saved['results']:
            new = rows[query_key(old)]
            for mode in old['scores']:
                for metric in ('psnr','low_fraction','covered_mse','low_mse'):
                    assert abs(new['scores'][mode][metric] - old['scores'][mode][metric]) < 1e-5
        runs.append(rows)
    assert runs[0].keys() == runs[1].keys()
    measured = []
    for key, baseline in runs[0].items():
        far = runs[1][key]
        with verified_image(folders[0], baseline['query_rasters']) as a, verified_image(folders[1], far['query_rasters']) as b:
            assert np.array_equal(a['target'], b['target']) and a['target'].shape == (480,640)
            modes = {mode: partition(a,b,mode,[r['scores'][mode] for r in (baseline, far)])
                     for mode in ('epf_predicted','epf_reference','epf_zero')}
        measured.append(dict(sequence=key[0], sources=key[1], target=key[2], extrapolation=key[2]>max(key[1]),
                             hashes=[r['query_rasters']['sha256'] for r in (baseline,far)], modes=modes))
    groups = {}
    for group, rows in [('wide', measured), ('extrapolation', [r for r in measured if r['extrapolation']])]:
        assert len(rows) == (18 if group == 'extrapolation' else 72)
        groups[group] = {mode: {region: {k: fmean(r['modes'][mode][region][k] for r in rows)
                                         for k in values} for region, values in regions.items()}
                         for mode, regions in rows[0]['modes'].items()}
    return dict(split='fixed_zurich_validation', delta='far minus parent', alpha_threshold=.5,
                summaries=groups, rows=measured)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.root), indent=2, allow_nan=False)+'\n')
