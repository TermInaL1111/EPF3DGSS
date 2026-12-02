"""Select a shared Event-DVLT interpolation before running any held-out evaluation."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

from summarize_visibility_fusion import METRICS, indexed, read_json, score


DEPTH = ('source_depth_absrel', 'source_depth_delta1', 'source_depth_metric_absrel')
FRACTIONS = {'original': 0., 'blend125': .125, 'blend250': .25, 'blend500': .5, 'refined': 1.}
SHORT_PSNR_TOLERANCE = .02
WIDE_PSNR_MIN_GAIN = .05


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def summarize(work, weights, results):
    reference = indexed(read_json(results / 'leaf_position/val_000000.json'), 'sequence', 'frame')
    domains = {domain: [key for key in reference if key[0].startswith('Town') == (domain == 'eventscape')]
               for domain in ('dsec', 'eventscape')}
    if list(map(len, domains.values())) != [27, 117]:
        raise ValueError('Expected the fixed 144 short validation windows')
    audited = read_json(weights / 'weights.json')
    wide_cameras = results / 'dsec_wide_nvs/cameras.json'
    camera_hash = digest(wide_cameras)
    wide_manifest = read_json(wide_cameras)
    wide_queries = {(name, tuple(window['frames'][i] for i in wide_manifest['source_offsets']),
                     window['frames'][offset], offset)
                    for name, sequence in wide_manifest['sequences'].items() if sequence['used_as_validation']
                    for window in sequence['windows'] for offset in wide_manifest['target_offsets']}
    subsets = {'all': sorted(wide_queries), 'extrapolation': sorted(key for key in wide_queries if key[-1] > 50)}
    if list(map(len, subsets.values())) != [72, 18]:
        raise ValueError('Expected 72 DSEC validation queries, of which 18 are extrapolation')
    original_hash = audited['inputs']['scene']
    prior = read_json(results / 'warm_geometry_swap/dsec.json')
    if prior['camera_manifest_sha256'] != camera_hash or prior['weights_sha256'] != original_hash:
        raise ValueError('Original wide reference differs from the original scene or cameras')
    short, wide, short_support, configs = {}, {}, None, []
    for name, fraction in FRACTIONS.items():
        arm, recorded = work / name, audited['arms'][name]
        config = read_json(arm / 'config.json')
        if not config['validation_only'] or config['steps'] != 0 or not config['known_source_intrinsics']:
            raise ValueError(f'{name}: expected frozen validation at known source intrinsics')
        if fraction != recorded['fraction']:
            raise ValueError(f'{name}: unexpected interpolation weight')
        for key, file in (('geometry_checkpoint', 'geometry'), ('init_head', 'scene')):
            path = weights / name / f'{file}.pt'
            if Path(config[key]) != path or digest(path) != recorded[f'{file}_sha256']:
                raise ValueError(f'{name}: evaluation did not use the prepared weights')
        configs.append({k: v for k, v in config.items() if k not in ('geometry_checkpoint', 'init_head', 'out')})
        rows = indexed(read_json(arm / 'val_000000.json'), 'sequence', 'frame')
        if rows.keys() != reference.keys():
            raise ValueError(f'{name}: validation windows differ')
        if name == 'original' and max(abs(score(rows[key], 'matched', 'psnr')
                                          - score(reference[key], 'matched', 'psnr')) for key in rows) > .002:
            raise ValueError('Short validation replay differs from the original render')
        support = {key: row['matched_source_depth_pixels'] for key, row in rows.items()}
        if short_support is not None and support != short_support:
            raise ValueError(f'{name}: labelled source pixels changed')
        short_support = support
        short[name] = {}
        for domain, keys in domains.items():
            labelled = [key for key in keys if support[key]]
            short[name][domain] = {
                'windows': len(keys), 'depth_windows': len(labelled),
                'depth_pixels': sum(support[key] for key in labelled),
                'depth': {metric: fmean(rows[key][f'matched_{metric}'] for key in labelled) for metric in DEPTH},
                **{condition: {metric: fmean(score(rows[key], condition, metric) for key in keys) for metric in METRICS}
                   for condition in ('matched', 'zero')},
            }
        endpoint = fraction in (0, 1)
        report = prior if endpoint else read_json(arm / 'wide_validation.json')
        if not endpoint and (report['weights_sha256'] != recorded['scene_sha256'] or
                             report['camera_manifest_sha256'] != camera_hash):
            raise ValueError(f'{name}: wide validation weight or camera hash does not match')
        label = 'epf_warm_full' if fraction == 1 else 'epf_predicted'
        selected_rows = {(row['sequence'], tuple(row['sources']), row['target'], row['target_offset']): row
                         for row in report['results'] if wide_manifest['sequences'][row['sequence']]['used_as_validation']}
        if set(selected_rows) != wide_queries or (not endpoint and len(report['results']) != len(wide_queries)):
            raise ValueError(f'{name}: evaluation differs from the 72 unique validation queries')
        wide[name] = {group: {metric: fmean(selected_rows[key]['scores'][label][metric] for key in keys)
                              for metric in METRICS} for group, keys in subsets.items()}
    if any(config != configs[0] for config in configs[1:]):
        raise ValueError('Frozen short evaluation settings differ')
    gates = {}
    for name in FRACTIONS:
        short_delta = {domain: short[name][domain]['matched']['psnr'] - short['original'][domain]['matched']['psnr']
                       for domain in domains}
        depth_delta = {domain: short[name][domain]['depth'][DEPTH[0]] - short['original'][domain]['depth'][DEPTH[0]]
                       for domain in domains}
        wide_delta = {group: wide[name][group]['psnr'] - wide['original'][group]['psnr'] for group in subsets}
        passes = (all(value <= 0 for value in depth_delta.values())
                  and all(value >= -SHORT_PSNR_TOLERANCE for value in short_delta.values())
                  and wide_delta['all'] >= WIDE_PSNR_MIN_GAIN and wide_delta['extrapolation'] >= 0)
        gates[name] = dict(short_psnr_delta=short_delta, short_aligned_absrel_delta=depth_delta,
                           wide_psnr_delta=wide_delta, passes=passes)
    candidates = [name for name in FRACTIONS if gates[name]['passes']]
    winner = max(candidates, key=lambda name: wide[name]['all']['psnr'], default=None)
    return dict(weights=audited, short=short, wide_validation=wide, validation_camera_sha256=camera_hash,
                rule=dict(max_short_psnr_regression=SHORT_PSNR_TOLERANCE, minimum_wide_psnr_gain=WIDE_PSNR_MIN_GAIN,
                          require_nonworse_aligned_absrel_in_both_domains=True, require_nonworse_wide_extrapolation=True),
                gates=gates, selected=winner)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'weights', 'results', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = summarize(args.work, args.weights, args.results)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
