"""Transfer each event geometry checkpoint into the same frozen scene head."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

from verify_matched_teacher_study import ARMS, check


METRICS = ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex')


def prepare(run, original):
    import torch

    training = check(run)
    base = torch.load(original, map_location='cpu', weights_only=True)
    if base['geometry'] != 'predicted' or base['f3']:
        raise ValueError('The shared head must use predicted geometry without F³')
    with original.open('rb') as stream:
        base_hash = file_digest(stream, 'sha256').hexdigest()
    if base_hash != '3d0f2bb98996d133b87d72ab10612ee0f6f6734dd2bd3fe7d1c42ab7e7f4058c':
        raise ValueError('Expected the fixed 12k visibility head')
    manifest = {'base_weights_sha256': base_hash, 'arms': training}
    original_weights = base['model']
    geometry = {name for name in original_weights
                if name != 'log_metric_scale' and not name.startswith(('gs_head.', 'geometry_features.', 'field_features.'))}
    for arm in ARMS:
        dest = run / arm
        state = torch.load(dest / 'latest.pt', map_location='cpu', weights_only=True)
        if geometry != state['model'].keys():
            raise ValueError(f'{arm}: geometry adapter keys differ from the frozen head')
        if any(original_weights[k].shape != state['model'][k].shape for k in geometry):
            raise ValueError(f'{arm}: incompatible geometry adapter shapes')
        combined = dict(base, model=original_weights | state['model'])
        output = dest / 'frozen_scene.pt'
        if output.exists():
            previous = torch.load(output, map_location='cpu', weights_only=True)
            if (previous['model'].keys() != combined['model'].keys() or
                    any(not torch.equal(value, previous['model'][key])
                        for key, value in combined['model'].items())):
                raise ValueError(f'{arm}: existing frozen scene differs')
        else:
            stage = output.with_suffix('.tmp')
            torch.save(combined, stage)
            stage.replace(output)
        with output.open('rb') as stream:
            manifest['arms'][arm]['frozen_scene_sha256'] = file_digest(stream, 'sha256').hexdigest()
    (run / 'render_weights.json').write_text(json.dumps(manifest, indent=2) + '\n')


def summarize(run, baseline):
    results = {}
    for domain in ('dsec', 'eventscape', 'mvsec'):
        native = domain == 'mvsec'
        filename = 'mvsec.json' if native else f'val_test_{domain}.json'
        fields = ('flight', 'start', 'sources', 'target') if native else ('sequence', 'frame')
        original = json.loads((baseline / filename).read_text())
        cohort = [tuple(row[k] for k in fields) for row in original]
        stats = {}
        for arm in ('original', *ARMS):
            if arm == 'original':
                rows = original
            else:
                path = run / arm / ('mvsec.json' if native else f'render/{filename}')
                rows = json.loads(path.read_text())
                if [tuple(row[k] for k in fields) for row in rows] != cohort:
                    raise ValueError(f'{domain}/{arm}: rendered windows differ')
            stats[arm] = {mode: {metric: fmean(row[mode][metric] if native else row[f'{mode}_{metric}']
                                               for row in rows) for metric in METRICS}
                          for mode in ('matched', 'zero')}
        results[domain] = dict(windows=len(cohort), methods=stats,
                               teacher_minus_supervised={mode: {metric: stats[ARMS[1]][mode][metric]
                                                                         - stats[ARMS[0]][mode][metric]
                                                               for metric in METRICS}
                                                         for mode in ('matched', 'zero')})
    dims = dict(weight_sources=json.loads((run / 'render_weights.json').read_text()), results=results)
    (run / 'render_comparison.json').write_text(json.dumps(dims, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'summarize'))
    parser.add_argument('run', type=Path)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.run, args.source)
    else:
        summarize(args.run, args.source)
