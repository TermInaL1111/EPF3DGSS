"""Replay paired NVS changes for the candidates already evaluated on the strict holdouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RASTER = 'source_raster_color/strict_holdout_1204'
EXPOSURE = 'event_exposure/evaluation_1204'
SPAN = 'span_feature_readout/evaluation_1204'
METHODS = {
    'source_raster_query': (RASTER, 'original', 'query', 'source_raster_color/validation_1204'),
    'event_exposure': (EXPOSURE, 'original_holdout', 'exposure_holdout', EXPOSURE),
    'short_source_span': (SPAN, 'original_holdout', 'short_holdout', 'span_feature_readout/validation_1204'),
    'varying_source_span': (SPAN, 'original_holdout', 'varying_holdout', 'span_feature_readout/validation_1204'),
}
METRICS = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')
MODES = ('matched', 'zero')
BOOTSTRAP = 10000


def by_key(rows, key):
    mapping = {key(row): row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError('The held-out report contains duplicate queries')
    return mapping


def score_pairs(base, model, groups, clustered=False):
    if model.shape != base.shape:
        raise ValueError('Paired arrays have different shape')
    keys = sorted(set(groups))
    indices = {key: [] for key in keys}
    for i, key in enumerate(groups):
        indices[key].append(i)
    delta = model - base
    direction = np.array([1, 1, -1, -1])
    signed_gain = delta * direction
    wins = (signed_gain > 0).sum(axis=0)
    output = dict(queries=len(delta), sequence_or_anchor_count=len(keys), metrics={})
    if clustered:
        count = np.array([len(indices[key]) for key in keys])
        sums = np.stack([delta[indices[key]].sum(axis=0) for key in keys])
        draws = np.random.default_rng(1204).integers(0, len(keys), size=(BOOTSTRAP, len(keys)))
        replicates = sums[draws].sum(axis=1) / count[draws].sum(axis=1)[:, None]
        interval = np.quantile(replicates, (.025, .975), axis=0)
    for i, key in enumerate(METRICS):
        result = dict(original_mean=float(base[:, i].mean()), candidate_mean=float(model[:, i].mean()),
                      candidate_minus_original=float(delta[:, i].mean()), improved_queries=int(wins[i]))
        if clustered:
            result['paired_sequence_resample_95pct'] = interval[:, i].tolist()
        output['metrics'][key] = result
    return output


def verify_selection(load, holdout, variant, phase):
    record = load(f'{holdout}/holdout.json')
    selection = load(f'{phase}/selection.json', expected=record['selection_sha256'])
    if holdout == RASTER:
        passed = variant in record['selected'] and selection['gates'][variant]['selected']
    elif holdout == EXPOSURE:
        passed = selection['selected']
    else:
        arm = variant.removesuffix('_holdout')
        passed = arm in record['selected'] and selection['selection'][arm]['selected']
    if not passed:
        raise ValueError(f'{variant} was not reported as validation selected')


def audit(results):
    hashes = {}

    def load(name, expected=None):
        raw = (results / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        if expected is not None and hashes[name] != expected:
            raise ValueError(f'The recorded validation-gate hash differs for {name}')
        return json.loads(raw)

    report, references = {}, {}
    for name, (root, original, candidate, selection) in METHODS.items():
        verify_selection(load, root, candidate, selection)
        modes = {}
        for domain, cardinality in (('dsec', 21), ('eventscape', 463)):
            path = f'val_test_{domain}.json'
            rows = [by_key(load(f'{root}/{arm}/{path}'), lambda row: (row['sequence'], row['frame']))
                    for arm in (original, candidate)]
            base, followup = rows
            if (set(base) != set(followup) or len(base) != cardinality
                    or any([base[key][field] for field in ('sources', 'target', 'matched_source_depth_pixels')]
                           != [followup[key][field] for field in ('sources', 'target', 'matched_source_depth_pixels')]
                           for key in base)):
                raise ValueError(f'{name}/{domain}: the paired queries or their depth support changed')
            keys = sorted(base)
            modes[domain] = {}
            for mode in MODES:
                values = [np.array([[arm[key][f'{mode}_{metric}'] for metric in METRICS] for key in keys])
                          for arm in rows]
                reference_keys, reference_values = references.setdefault((domain, mode), (keys, values[0]))
                if keys != reference_keys or not np.allclose(values[0], reference_values, rtol=0, atol=2e-4):
                    raise ValueError(f'{name}/{domain}: the original replay differs across studies')
                modes[domain][mode] = score_pairs(*values, [key[0] for key in keys], clustered=domain == 'eventscape')

        def wide_key(row):
            return row['sequence'], tuple(row['sources']), row['target']

        rows = [by_key(load(f'{root}/{arm}/wide.json')['results'], wide_key) for arm in (original, candidate)]
        if rows[0].keys() != rows[1].keys() or len(rows[0]) != 12 or {key[0] for key in rows[0]} != {'thun_00_a'}:
            raise ValueError(f'{name}: the twelve Thun queries changed')
        modes['thun_long'] = {}
        for mode in ('epf_predicted', 'epf_zero'):
            keys = sorted(rows[0])
            values = [np.array([[arm[key]['scores'][mode][metric] for metric in METRICS] for key in keys]) for arm in rows]
            reference_keys, reference_values = references.setdefault(('thun_long', mode), (keys, values[0]))
            if keys != reference_keys or not np.allclose(values[0], reference_values, rtol=0, atol=2e-4):
                raise ValueError(f'{name}: the long-view original replay differs across studies')
            modes['thun_long'][mode] = score_pairs(*values, [key[1] for key in keys])
        report[name] = modes
    return dict(bootstrap=dict(draws=BOOTSTRAP, seed=1204, unit='EventScape sequence',
                               scope='percentile intervals within the recorded Town05 held-out sequences'),
                differences='candidate minus its recorded original replay', reports=report, input_sha256=hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = audit(args.results)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
