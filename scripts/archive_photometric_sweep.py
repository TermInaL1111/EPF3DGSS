"""Archive a completed photometric sweep and replay its paired score summaries."""

import argparse
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from summarize_photometric_sweep import LOSSES, STEPS, digest, read_json, select, test

CAMERA_KEYS = ('dsec_temporal_cameras', 'eventscape_cameras')
TEST_KEYS = ('geometry_checkpoint', 'geometry', 'head', 'target_offset', 'known_source_intrinsics',
             'eventscape_root', *CAMERA_KEYS)


def archive(run, backup, destination, cameras):
    selection = read_json(run / 'selection.json')
    comparison = read_json(run / 'comparison.json')
    config = read_json(run / 'control' / 'config.json')
    hashes = {key: digest(Path(config[key])) for key in ('init_head', 'geometry_checkpoint')}
    for key in CAMERA_KEYS:
        live = Path(config[key])
        for split in ('train', 'val', 'test'):
            name = f'{split}.json'
            if (live / name).read_bytes() != (cameras / live.name / name).read_bytes():
                raise ValueError(f'Different {key} {split} camera manifest')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / destination.name
        stage.mkdir()
        for arm in LOSSES:
            folder = stage / arm
            folder.mkdir()
            for name in ('config.json', 'train.jsonl', 'val_000000.json', f'val_{STEPS:06}.json'):
                copy2(run / arm / name, folder / name)
            for step in (STEPS // 2, STEPS):
                relative = f'{arm}/step_{step:06}.pt'
                hashes[relative] = digest(backup / relative)
                if hashes[relative] != digest(run / relative):
                    raise ValueError(f'Backup hash mismatch for {relative}')
        for arm in dict.fromkeys(('control', selection['selected'])):
            name = f'test_{arm}'
            test_config = read_json(run / name / 'config.json')
            checkpoint = backup / arm / f'step_{STEPS:06}.pt'
            if (test_config['steps'] != 0 or not test_config.get('appearance_control')
                    or Path(test_config['init_head']).resolve() != checkpoint.resolve()
                    or any(test_config[key] != config[key] for key in TEST_KEYS)):
                raise ValueError(f'Test configuration diverges from the validation lock for {arm}')
            copytree(run / name, stage / name, ignore=lambda _, names: {
                item for item in names if item.endswith('.pt') or item == '.lock'})
        for name in ('selection.json', 'comparison.json'):
            copy2(run / name, stage / name)
        (stage / 'checkpoint_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
        replay = select(stage, cameras, hashes)
        if replay != selection or test(stage, replay, cameras) != comparison:
            raise ValueError('Archived output fails independent replay')
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'backup', 'destination', 'cameras'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    archive(args.run, args.backup, args.destination, args.cameras)
