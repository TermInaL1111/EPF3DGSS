"""Verify source/target identity and summarize DSEC wide-view runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from summarize_multiscene_gaussians import METRICS


def summarize(directory, filenames):
    manifest_path = directory / 'cameras.json'
    manifest = json.loads(manifest_path.read_text())
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    targets = manifest['target_offsets']
    if manifest['source_offsets'] != [0, 50]:
        raise ValueError('Expected 50-frame source pairs')
    expected = {(name, tuple(span['frames'][offset] for offset in (0, 50)), span['frames'][offset])
                for name, sequence in manifest['sequences'].items()
                for span in sequence['windows'] for offset in targets}
    variants = {}
    for filename in filenames:
        run = json.loads((directory / filename).read_text())
        if run['camera_manifest_sha256'] != digest:
            raise ValueError(f'{filename} used different poses or frames')
        for row in run['results']:
            key = row['sequence'], tuple(row['sources']), row['target']
            if key not in expected or row['target_offset'] != row['target'] - row['sources'][0]:
                raise ValueError(f'{filename} contains an unknown target view: {key}')
            for model, metrics in row['scores'].items():
                scores = variants.setdefault(model, {})
                if key in scores or metrics.keys() != METRICS.keys():
                    raise ValueError(f'Duplicate view or missing metric in {model}: {key}')
                scores[key] = metrics
    for model, rows in variants.items():
        if rows.keys() != expected:
            raise ValueError(f'{model} has {len(rows)} of {len(expected)} target views')

    def score(keys):
        return {model: {metric: mean(rows[key][metric] for key in keys) for metric in METRICS}
                for model, rows in variants.items()}

    keys = sorted(expected)
    baselines = [r['source_displacement_m'] for s in manifest['sequences'].values() for r in s['windows']]
    sequences = {name: [key for key in keys if key[0] == name] for name in manifest['sequences']}
    strict = [key for key in keys if not manifest['sequences'][key[0]]['used_as_validation']]
    return dict(camera_manifest_sha256=digest, views=len(keys), spans=len(baselines),
                sequences=len(sequences), source_displacement_m=dict(
                    minimum=min(baselines), median=median(baselines), maximum=max(baselines)),
                all=score(keys), by_sequence={name: score(rows) for name, rows in sequences.items()},
                by_target_offset={offset: score([key for key in keys if key[2] - key[1][0] == offset])
                                  for offset in targets},
                never_used_as_validation=dict(views=len(strict), scores=score(strict)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('inputs', nargs='+', help='Evaluation JSON filenames in directory')
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.directory, args.inputs), indent=2, allow_nan=False) + '\n')
