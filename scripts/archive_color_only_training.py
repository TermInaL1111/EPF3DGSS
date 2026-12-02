"""Replay the color-only study and preserve its validation and scored held-out cohorts."""

import argparse
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from summarize_visibility_fusion import TEST_COUNTS, compare, indexed, read_json
from verify_color_only_training import ARMS, digest, select

REPLICA = ('office0','office2','office3','room0','room2')


def test_scores(run, baseline, replica):
    domains = {}
    for dataset, count in TEST_COUNTS.items():
        mvsec = dataset == 'mvsec'
        file = 'mvsec.json' if mvsec else f'val_test_{dataset}.json'
        keys = ('flight','start') if mvsec else ('sequence','frame')
        existing = indexed(read_json(baseline/file), *keys)
        arms = {'average':existing}
        for arm in ARMS:
            rows = indexed(read_json(run/f'test_{arm}'/file), *keys)
            if mvsec and any(rows[key][field] != existing[key][field]
                             for key in existing for field in ('sources','target','query_raster_intrinsics')):
                raise ValueError(f'{dataset} query specification changed for {arm}')
            arms[arm] = rows
        if len(existing) != count:
            raise ValueError(f'Unexpected sizes for {dataset}')
        domains[dataset] = compare(arms,('matched','zero','zero_appearance'))
    indoor = {}
    for scene in REPLICA:
        original = read_json(replica/scene/'results.json')
        records = {'baseline':original['scores']}
        for arm in ARMS:
            row = read_json(run/f'test_{arm}'/'replica'/scene/'results.json')
            for name in ('config_sha256','events_sha256','timestamp_sha256','reference_pose_sha256'):
                if original[name] != row[name]:
                    raise ValueError(f'Replica cohort changed for {scene}, {arm}: {name}')
            fields = ('target_frame','source_frames')
            def keys(record):
                return [tuple(item[field] for field in fields) for item in record['rows']]
            if keys(row) != keys(original) or len(row['rows']) != 49:
                raise ValueError(f'Replica frames changed for {scene}, {arm}')
            if abs(row['trajectory']['ate_m']-original['trajectory']['ate_m']) > .0001:
                raise ValueError(f'Frozen Replica geometry changed for {scene}, {arm}')
            records[arm] = row['scores']
        indoor[scene] = records
    return dict(domains=domains, replica=indoor)


def archive(run, backups, baseline, replica, destination):
    choice = read_json(run/'selection.json')
    if json.loads(json.dumps(select(run))) != choice:
        raise ValueError('Saved validation selection failed replay')
    test = test_scores(run,baseline,replica) if choice['selected'] == 'source' else None
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch)/destination.name
        stage.mkdir()
        for arm in ARMS:
            folder = stage/arm
            folder.mkdir()
            for name in ('config.json','train.jsonl','val_000000.json','val_002000.json',
                         'preview_000000.png','preview_002000.png'):
                copy2(run/arm/name,folder/name)
            for step, weight in choice['checkpoints'][arm].items():
                if digest(backups/arm/f'step_{int(step):06}.pt') != weight['sha256']:
                    raise ValueError(f'{arm}: weight backup mismatch')
            if test:
                name = f'test_{arm}'
                copytree(run/name,stage/name)
        copy2(run/'selection.json',stage/'selection.json')
        data = dict(selection=choice, held_out=test is not None, test=test)
        (stage/'comparison.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','backups','baseline','replica','destination'):
        parser.add_argument(key,type=Path)
    archive(**vars(parser.parse_args()))
