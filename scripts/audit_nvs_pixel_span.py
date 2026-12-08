"""Verify paired long-query supervision of the full pixel-first Gaussian head."""

import argparse
import json
from statistics import fmean
from pathlib import Path

import torch

from audit_nvs_504 import ROOT, digest, index, read, scores
from audit_nvs_pixel_attributes import WORK as PIXEL_WORK, compare_geometry
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames


WORK = ROOT.parent / 'nvs_pixel_span_1208'
BASE = PIXEL_WORK / 'pixel_train/step_012000.pt'
ARMS = ('short', 'varying')


def audit(phase, work=WORK):
    assert read(PIXEL_WORK / 'validation_audit.json')['selected']
    smoke = phase == 'smoke'
    count, step = (4, 24) if smoke else (144, 12000)
    options, logs, observations, checksums = {}, {}, {}, {}
    base_model = torch.load(BASE, map_location='cpu', weights_only=True)['model']
    for arm in ARMS:
        folder = work / f'{arm}_{phase}'
        config = read(folder / 'config.json')
        assert config.pop('dsec_span_sources') == arm
        config.pop('out')
        assert Path(config['init_head']) == BASE and config['mse_weight'] == 1
        assert config['steps'] == step and config['validation_only']
        options[arm] = config
        weights = folder / f'step_{step:06d}.pt'
        record = torch.load(weights, map_location='cpu', weights_only=True)
        model = record['model']
        assert record['step'] == step and record['image_size'] == 504
        assert record['head'] == 'octree_pixel_visibility_pixel_attributes' and model.keys() == base_model.keys()
        changed = {k for k in model if not torch.equal(model[k], base_model[k])}
        assert changed and all(k.startswith(('gs_head.', 'field_features.', 'geometry_features.')) for k in changed)
        assert any(k.startswith('gs_head.') for k in changed)
        checksums[arm] = digest(weights)
        logs[arm] = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
        assert [row['step'] for row in logs[arm]] == list(range(1, step + 1))
        observations[arm] = index(read(folder/f'val_{step:06d}.json'), count)
        if smoke:
            replay = index(read(work/f'{arm}_replay/val_000000.json'), count)
            compare_geometry(observations[arm], replay)
            assert max(abs(observations[arm][k][f'{mode}_psnr'] - replay[k][f'{mode}_psnr'])
                       for k in replay for mode in ('matched', 'zero')) < .002
    assert options['short'] == options['varying']
    spans = set()
    changed_sources = 0
    keys = ('sequence', 'frame')
    for first, second in zip(logs['short'], logs['varying'], strict=True):
        assert tuple(first[key] for key in keys) == tuple(second[key] for key in keys)
        if first['sequence'].startswith('DSEC-span/'):
            assert first['target'] == second['target'] and first['sources'][0] == second['sources'][0]
            assert first['sources'][1] - first['sources'][0] == 2
            span = second['sources'][1] - second['sources'][0]
            assert span in (12, 24, 50) and second['sources'][1] != second['target']
            spans.add(span)
            changed_sources += 1
    assert changed_sources and (smoke or spans == {12, 24, 50})
    first, second = (observations[arm] for arm in ARMS)
    compare_geometry(first, second)
    result = dict(weights_sha256=checksums, base_sha256=digest(BASE),
                  manifest_sha256=options['short']['dsec_span_training_sha256'],
                  modified_source_updates=changed_sources, observed_source_spans=sorted(spans))
    if options['short'].get('dsec_span_replace'):
        prior_log = PIXEL_WORK / 'pixel_train/train.jsonl'
        eventscape_updates = 0
        with prior_log.open() as stream:
            for row in logs['short']:
                prior = json.loads(next(stream))
                is_eventscape = prior['sequence'].startswith('Town')
                assert is_eventscape == row['sequence'].startswith('Town')
                eventscape_updates += is_eventscape
                if not row['sequence'].startswith('DSEC-span/'):
                    assert all(row[key] == prior[key] for key in ('sequence', 'frame'))
        result['unchanged_eventscape_updates'] = eventscape_updates
    if smoke:
        return result
    reference = index(read(PIXEL_WORK/'pixel_train/val_012000.json'), count)
    compare_geometry(reference, first)
    result['short'] = {}
    for domain in ('dsec', 'eventscape'):
        keys = [k for k in reference if k[0].startswith('Town') == (domain == 'eventscape')]
        result['short'][domain] = {
            label: scores({k:rows[k] for k in keys})
            for label, rows in (('prior', reference), ('short', first), ('varying', second))}
    prior = read(PIXEL_WORK/'pixel_train/wide.json')
    wide = {'prior': {frames(row):row for row in prior['results']}}
    for arm in ARMS:
        current = read(work/f'{arm}_train/wide.json')
        assert current['camera_manifest_sha256'] == prior['camera_manifest_sha256']
        assert current['weights_sha256'] == checksums[arm] and len(current['results']) == 72
        wide[arm] = {frames(row):row for row in current['results']}
        assert wide[arm].keys() == wide['prior'].keys()
    result['wide'] = {
        group: {label: {mode: fmean(row['scores'][mode]['psnr'] for key, row in rows.items()
                                    if group == 'all' or key[-1] > 50)
                        for mode in ('epf_predicted', 'epf_zero')} for label, rows in wide.items()}
        for group in ('all', 'extrapolation')}
    near_preserved = all(
        x['varying']['matched']['psnr'] >= max(x[k]['matched']['psnr'] for k in ('prior', 'short')) - SHORT_PSNR_TOLERANCE
        for x in result['short'].values())
    all_wide, far = (result['wide'][group] for group in ('all', 'extrapolation'))
    result['selected'] = near_preserved and (
        all_wide['varying']['epf_predicted'] >= max(all_wide[k]['epf_predicted'] for k in ('prior', 'short')) + WIDE_PSNR_MIN_GAIN
        and far['varying']['epf_predicted'] >= max(far[k]['epf_predicted'] for k in ('prior', 'short')) - SHORT_PSNR_TOLERANCE)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'train'))
    parser.add_argument('--work', type=Path, default=WORK)
    args = parser.parse_args()
    print(json.dumps(audit(args.phase, args.work), indent=2, allow_nan=False))
