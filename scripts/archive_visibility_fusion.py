"""Collect and reproduce the completed octree appearance fusion experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from plot_source_view_supervision import plot
from summarize_visibility_fusion import HEADS, held_out, read_json, select


def checksum(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path.resolve()), 'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}


def archive(run, destination, cameras):
    selection = read_json(run / 'selection.json')
    comparison = read_json(run / 'comparison.json')
    selected = selection['selected']
    steps = selection['steps']
    config = read_json(run / 'average' / 'config.json')
    for key in ('dsec_temporal_cameras', 'eventscape_cameras'):
        live = Path(config[key])
        for split in ('train', 'val', 'test'):
            name = f'{split}.json'
            if (live / name).read_bytes() != (cameras / live.name / name).read_bytes():
                raise ValueError(f'Archived {key} {split} camera manifest differs from training source')

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / destination.name
        stage.mkdir()
        hashes = {key: checksum(Path(config[key])) for key in ('init_head', 'geometry_checkpoint')}
        for arm in HEADS:
            folder = stage / arm
            folder.mkdir()
            for name in ('config.json', 'train.jsonl'):
                copy2(run / arm / name, folder / name)
            for artifact in (run / arm).glob('val_*.json'):
                copy2(artifact, folder / artifact.name)
            for step in (4000, 8000, steps):
                path = f'{arm}/step_{step:06}.pt'
                hashes[path] = checksum(run / path)
        for arm in ('average', selected):
            name = f'test_{arm}'
            folder = stage / name
            folder.mkdir()
            test_config = read_json(run / name / 'config.json')
            train_config = read_json(run / arm / 'config.json')
            checkpoint = f'{arm}/step_{steps:06}.pt'
            if (test_config['steps'] != 0 or not test_config.get('appearance_control') or
                    Path(test_config['init_head']).resolve() != (run / checkpoint).resolve() or
                    any(test_config[key] != train_config[key] for key in
                        ('head', 'geometry', 'geometry_checkpoint', 'target_offset', 'known_source_intrinsics',
                         'dsec_temporal_cameras', 'eventscape_cameras', 'eventscape_root'))):
                raise ValueError(f'Test configuration differs from the locked protocol for {arm}')
            for item in ('config.json', 'val_test_dsec.json', 'val_test_eventscape.json',
                         'preview_test_dsec.png', 'preview_test_eventscape.png', 'mvsec.json', 'mvsec_preview.json'):
                copy2(run / name / item, folder / item)
            copytree(run / name / 'mvsec_preview', folder / 'mvsec_preview')
        for name in ('selection.json', 'comparison.json', 'gpu0.log', 'gpu1.log',
                     'test_average.log', 'test_selected.log'):
            copy2(run / name, stage / name)
        (stage / 'checkpoint_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
        replay = select(stage, cameras)
        if replay != selection or held_out(stage, replay, cameras) != comparison:
            raise ValueError('The archived windows and scores do not reproduce the experiment')
        plot(stage, stage / 'same_window_renders.png', steps, visibility_selection=selected)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('cameras', type=Path)
    args = parser.parse_args()
    archive(args.run, args.destination, args.cameras)
