"""Verify paired DSEC validation queries and summarize the frozen GS interventions."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest


def average(records):
    keys = records[0].keys()
    if any(row.keys() != keys for row in records):
        raise ValueError('A score is missing for one or more queries')
    return {name: fmean(row[name] for row in records) for name in keys}


def summarize(root, camera_manifest):
    manifest = json.loads(camera_manifest.read_text())
    offsets = manifest['source_offsets']
    expected = {
        (name, tuple(span['frames'][i] for i in offsets), span['frames'][j])
        for name, clip in manifest['sequences'].items()
        if clip['used_as_validation']
        for span in clip['windows']
        for j in manifest['target_offsets']
    }
    all_rows = []
    summaries = {}
    for width in (224, 504):
        payload = json.loads((root / f'{width}_validation.json').read_text())
        rows = {(row['sequence'], tuple(row['sources']), row['target']): row for row in payload['results']}
        if len(rows) != len(payload['results']) or rows.keys() != expected:
            raise ValueError('Expected every fixed Zurich validation query exactly once')
        if payload['camera_manifest_sha256'] != digest(camera_manifest):
            raise ValueError('Camera manifest has changed')
        if any(row.get('input_image_size', [168,224]) != [width*3//4,width] for row in rows.values()):
            raise ValueError('Evaluation ran with incorrect model resolution')
        summaries[str(width)] = {'weights_sha256': payload['weights_sha256']}
        all_rows.append(rows)
        for name, keys in {
            'all': sorted(rows),
            'extrapolation': sorted(key for key,row in rows.items() if row['target_offset'] > offsets[-1]),
        }.items():
            views = [rows[k] for k in keys]
            sources = {(r['sequence'], tuple(r['sources'])): r for r in views}
            scores = {label: average([r['scores'][label] for r in views]) for label in views[0]['scores']}
            photometry = {label: average([r['target_fitted_photometry'][label] for r in views])
                          for label in views[0]['target_fitted_photometry']}
            geometry = average([r['metric_geometry']['epf_predicted'] for r in sources.values()])
            summaries[str(width)][name] = dict(queries=len(views), source_pairs=len(sources), scores=scores,
                                                target_fitted_photometry=photometry, geometry=geometry)
    for key, left in all_rows[0].items():
        if left['depth_scored_pixels'] != all_rows[1][key]['depth_scored_pixels']:
            raise ValueError('The geometry comparison must use equal valid depth support')
    return dict(camera_manifest_sha256=digest(camera_manifest), resolutions=summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'camera_manifest'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.camera_manifest), indent=2, allow_nan=False))
