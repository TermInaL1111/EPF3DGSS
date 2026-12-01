"""Check pairing and aggregate metric readout geometry and novel views."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median


def summarize(run, direction=False):
    manifest = json.loads((run/'pairs.json').read_text())
    train_sequences = set(manifest['train_sequences'])
    val_sequences = set(manifest['validation_sequences'])
    test_sequences = set(manifest['strict_holdout_sequences'])
    if train_sequences & (val_sequences | test_sequences) or val_sequences & test_sequences:
        raise ValueError('Overlapping metric readout sequences')
    features = json.loads((run/'features.json').read_text())
    if features['pairs_sha256'] != sha256((run/'pairs.json').read_bytes()).hexdigest():
        raise ValueError('Training feature cache does not match pairs')
    source_keys = {(row['sequence'],tuple(row['frames'])) for row in features['rows']}
    if source_keys != {(row['sequence'],tuple(row['frames'])) for row in manifest['pairs']}:
        raise ValueError('Training features and timestamps differ from the manifest')
    sample_indices = {}
    arms = ('constant','anchor','adaptive') if direction else ('scale','constant','conditioned')
    for arm in arms:
        steps = [json.loads(line) for line in (run/f'{arm}.jsonl').read_text().splitlines()]
        if [row['step'] for row in steps] != list(range(1,len(steps)+1)):
            raise ValueError(f'Non-contiguous step budget for {arm}')
        sample_indices[arm] = [row['indices'] for row in steps]
    if any(sample_indices[arm]!=sample_indices[arms[0]] for arm in arms[1:]):
        raise ValueError('Metric readout arms differ in their training mini-batches')
    report = json.loads((run/'dsec.json').read_text())
    if report['weights_sha256'] != features['weights_sha256']:
        raise ValueError('Evaluation used a different frozen scene checkpoint')
    rows = report['results']
    evaluation_sequences = val_sequences | test_sequences
    if any(row['sequence'] in train_sequences or row['sequence'] not in evaluation_sequences for row in rows):
        raise ValueError('Scoring used a sequence outside the held-out splits')
    if len(rows) != len({(row['sequence'],row['target'],tuple(row['sources'])) for row in rows}):
        raise ValueError('Duplicate NVS target')
    subsets = {
        'all': rows,
        'interpolation': [row for row in rows if row['target_offset'] < 50],
        'extrapolation': [row for row in rows if row['target_offset'] > 50],
        'validation': [row for row in rows if row['sequence'] in val_sequences],
        'strict_holdout': [row for row in rows if row['sequence'] in test_sequences],
        'strict_holdout_extrapolation': [row for row in rows if row['sequence'] in test_sequences and row['target_offset'] > 50],
    }
    results = {}
    for name, selected in subsets.items():
        if not selected:
            continue
        pairs = {(row['sequence'],tuple(row['sources'])):row for row in selected}
        nvs = {arm:{metric:fmean(row['scores'][arm][metric] for row in selected) for metric in scores}
               for arm,scores in selected[0]['scores'].items()}
        geom = {arm:{metric:fmean(row['metric_geometry'][arm][metric] for row in pairs.values()) for metric in scores}
                for arm,scores in selected[0]['metric_geometry'].items()}
        coverage = median(pixels/(480*640) for row in pairs.values() for pixels in row['depth_scored_pixels'])
        if direction:
            for row in pairs.values():
                geometry = row['metric_geometry']
                original = geometry['epf_predicted']
                for arm,scores in geometry.items():
                    if scores['unscaled_absrel'] != original['unscaled_absrel']:
                        raise ValueError(f'{arm} changed source depth in the direction readout')
                    if arm.endswith('_only') and abs(scores['source_displacement_m']-original['source_displacement_m'])>1e-4:
                        raise ValueError(f'{arm} changed displacement in the direction-only readout')
        else:
            original = geom['epf_predicted']['translation_direction_error_deg']
            if any(abs(scores['translation_direction_error_deg']-original) > .03 for scores in geom.values()):
                raise ValueError('Metric readout changed the input translation direction')
        baseline = nvs['epf_predicted']
        delta = {arm:{metric:scores[metric]-baseline[metric] for metric in scores}
                 for arm,scores in nvs.items() if arm!='epf_predicted'}
        psnr_wins = {arm:sum(row['scores'][arm]['psnr']>row['scores']['epf_predicted']['psnr'] for row in selected)
                     for arm in delta}
        results[name] = dict(targets=len(selected),source_pairs=len(pairs),source_depth_coverage=coverage,
                             nvs=nvs,delta_nvs_vs_epf=delta,psnr_wins_vs_epf=psnr_wins,geometry=geom)
    key = 'direction_readouts_sha256' if direction else 'metric_readouts_sha256'
    return dict(weights_sha256=report['weights_sha256'],camera_manifest_sha256=report['camera_manifest_sha256'],
                **{key:report[key]},train_sequences=manifest['train_sequences'],
                training_pairs=len(source_keys),steps_per_arm=len(sample_indices[arms[0]]),
                train_depth_coverage_median=median(p/(480*640) for row in features['rows'] for p in row['scored_pixels']),
                validation_sequences=manifest['validation_sequences'],strict_holdout_sequences=manifest['strict_holdout_sequences'],
                results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--direction',action='store_true')
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.run,args.direction),indent=2,allow_nan=False)+'\n')
