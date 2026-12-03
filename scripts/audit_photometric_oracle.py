"""Compare fixed validation renders with target-fitted grayscale corrections."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from select_geometry_interpolation import digest
from summarize_visibility_fusion import indexed, read_json


def audit(work, results):
    config = read_json(work / 'config.json')
    if (not config['photometric_oracle'] or not config['validation_only'] or config['steps']
            or not config['known_source_intrinsics']):
        raise ValueError('Expected a frozen validation-only photometric diagnostic')
    reference_path = results / 'warm_geometry_interpolation/original/val_000000.json'
    report_path = work / 'val_000000.json'
    reference = indexed(read_json(reference_path), 'sequence', 'frame')
    rows = indexed(read_json(report_path), 'sequence', 'frame')
    if set(rows) != set(reference) or len(rows) != 144:
        raise ValueError('Fixed validation queries changed')
    groups = {}
    for domain in ('dsec', 'eventscape'):
        keys = [key for key in sorted(rows) if key[0].startswith('Town') == (domain == 'eventscape')]
        groups[domain] = dict(queries=len(keys))
        for mode in ('matched', 'zero'):
            replay_error = max(abs(rows[key][f'{mode}_psnr'] - reference[key][f'{mode}_psnr']) for key in keys)
            if replay_error > .002 or any(rows[key][f'{mode}_gaussian_count']
                                          != reference[key][f'{mode}_gaussian_count'] for key in keys):
                raise ValueError(f'{domain}/{mode}: original rendering changed')
            for key in keys:
                row = rows[key]
                if (row['sources'] != [key[1], key[1] + 2] or row['target'] != key[1] + 4
                        or row['matched_source_depth_pixels'] != reference[key]['matched_source_depth_pixels']):
                    raise ValueError(f'{key}: scene, query or source depth labels changed')
            baseline = [rows[key][f'{mode}_psnr'] for key in keys]
            photometric = [rows[key][f'{mode}_photometric_oracle'] for key in keys]
            values = {name: fmean(row[name] for row in photometric)
                      for name in ('offset_psnr', 'affine_psnr', 'offset', 'contrast')}
            groups[domain][mode] = dict(direct_psnr=fmean(baseline), **values,
                                        max_direct_replay_db=replay_error,
                                        offset_gain_db=values['offset_psnr'] - fmean(baseline),
                                        affine_gain_db=values['affine_psnr'] - fmean(baseline),
                                        affine_at_least_19_db=sum(row['affine_psnr'] >= 19 for row in photometric))
    return dict(protocol='fit each correction using the target on the fixed validation cohort',
                results=groups, original_reference_sha256=digest(reference_path),
                scores_sha256=digest(report_path), weights_sha256=digest(Path(config['init_head'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'results', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = audit(args.work, args.results)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
