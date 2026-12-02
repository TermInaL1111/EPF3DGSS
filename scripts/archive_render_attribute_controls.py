"""Verify and archive the fixed-geometry color and scale diagnostics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from statistics import fmean
from tempfile import TemporaryDirectory

from summarize_visibility_fusion import indexed, read_json, score
from summarize_multiscene_gaussians import METRICS

ARMS = ('target_color', 'half_scale', 'target_color_half_scale')


def archive(run, baseline, destination):
    report = {}
    config = read_json(run / 'config.json')
    arms_to_measure = (*ARMS,'source_color') if config.get('render_source_color') else ARMS
    event_inputs = {}
    if config.get('event_source_intensity'):
        import numpy as np

        intensity = Path(config['event_source_intensity'])
        with np.load(intensity, allow_pickle=False) as contents:
            event_inputs = json.loads(str(contents['metadata']))
        event_inputs['intensity_sha256'] = sha256(intensity.read_bytes()).hexdigest()
        arms_to_measure += ('event_color','event_color_blend')
        if config.get('event_detail_control'):
            arms_to_measure += ('event_color_matched','event_high_frequency')
    for dataset in ('dsec', 'eventscape'):
        name = f'val_test_{dataset}.json'
        rows = indexed(read_json(run / name), 'sequence', 'frame')
        reference = indexed(read_json(baseline / name), 'sequence', 'frame')
        count = min(config['test_limit'],len(reference))
        keys = list(reference)
        expected = [keys[i*(len(keys)-1)//max(1,count-1)] for i in range(count)]
        if list(rows) != expected:
            raise ValueError(f'{dataset}: diagnostics contain unregistered test windows')
        deviations = [abs(score(row, 'matched', metric) - score(reference[key], 'matched', metric))
                      for key, row in rows.items() for metric in METRICS]
        if max(deviations) > .001:
            raise ValueError(f'{dataset}: unmodified render differs from the reference')
        arms = {'matched': {m: fmean(score(row, 'matched', m) for row in rows.values()) for m in METRICS}}
        for arm in arms_to_measure:
            arms[arm] = {m: fmean(row['render_attribute_controls'][arm][m] for row in rows.values())
                         for m in METRICS}
        report[dataset] = dict(
            windows=len(rows), source_windows=[list(key) for key in rows], means=arms,
            max_baseline_metric_drift=max(deviations),
            psnr_delta={arm: arms[arm]['psnr']-arms['matched']['psnr'] for arm in arms_to_measure},
        )
    hashes = {key: sha256(Path(config[key]).read_bytes()).hexdigest()
              for key in ('geometry_checkpoint', 'init_head')}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / destination.name
        stage.mkdir()
        for source in ('config.json', 'val_test_dsec.json', 'val_test_eventscape.json',
                       'attribute_controls_test_dsec.png', 'attribute_controls_test_eventscape.png'):
            copy2(run / source, stage / source)
        data = dict(sha256=hashes, results=report,
                    protocol='target-color oracle uses test labels; scale-only changes no color or opacity')
        if event_inputs:
            data['event_source_intensity'] = event_inputs
        (stage / 'comparison.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('run','baseline','destination'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    archive(args.run, args.baseline, args.destination)
