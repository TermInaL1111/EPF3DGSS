"""Verify and archive warm geometry refinement and the frozen-head evaluations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from statistics import fmean
from tempfile import TemporaryDirectory

from summarize_visibility_fusion import METRICS as IMAGE_METRICS, compare, indexed
from summarize_warm_geometry_wide import summarize as summarize_wide
from verify_matched_teacher_study import METRICS as GEOMETRY_METRICS


ARMS = ('depth', 'depth_pose')
LABELS = dict(zip(ARMS, ('depth_supervised', 'depth_with_rgb_teacher'), strict=True))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_training(run, backups):
    initial, schedules, comparable, saved = [], [], [], {}
    weights = read(run / 'evaluation_weights.json')
    for arm in ARMS:
        folder = run / arm
        config = read(folder / 'config.json')
        comparable.append({k: v for k, v in config.items() if k not in ('out', 'refine_geometry')})
        if config['refine_geometry'] != arm or config['schedule_steps'] != 2000:
            raise ValueError(f'{arm}: wrong refinement or step budget')
        initial.append((folder / 'initial_adapter_sha256.txt').read_text().strip())
        rows = [json.loads(line) for line in (folder / 'train.jsonl').read_text().splitlines()]
        schedules.append([(row['step'], row['sequence'], row['frames'], row['K']) for row in rows])
        saved[arm] = {'geometry_sha256': digest(folder / 'latest.pt'),
                      'scene_sha256': digest(folder / 'frozen_scene.pt'), 'snapshots': {}}
        if weights[arm] != {'adapter_sha256': saved[arm]['geometry_sha256'],
                            'scene_sha256': saved[arm]['scene_sha256']}:
            raise ValueError(f'{arm}: evaluation checkpoint differs')
        for step in (500, 1000, 1500, 2000):
            name = f'step_{step:06}.pt'
            file_hash = digest(folder / name)
            if file_hash != digest(backups / arm / name):
                raise ValueError(f'{arm}: checkpoint backup mismatch at {step}')
            saved[arm]['snapshots'][str(step)] = file_hash
    if (initial[0] != initial[1] or comparable[0] != comparable[1] or schedules[0] != schedules[1]
            or [r[0] for r in schedules[0]] != list(range(1, 2001))):
        raise ValueError('Initialization, step budget or sampling differ')
    return dict(steps=2000, initial_adapter_sha256=initial[0], weights=saved)


def verify_geometry(run, results):
    answer = {}
    for domain, count, key, original, original_label, support in (
        ('dsec', 207, ('sequence', 'start'), 'dsec_18frame.json', 'eventscape_realm', 'scored_pixels'),
        ('eventscape', 948, ('sequence', 'start'), 'eventscape_18frame.json', 'realm', 'valid_pixels'),
        ('mvsec', 72, ('flight', 'start'), None, None, 'valid_pixels'),
    ):
        if original:
            source = (run / 'eventscape_original_geometry.json' if domain == 'eventscape'
                      else results / 'monocular_geometry' / original)
            base = indexed(read(source)['rows'], *key)
            paired = indexed(read(run / f'{domain}_geometry.json')['rows'], *key)
            stocks = {arm: paired for arm in ARMS}
            labels = {'original': original_label, **LABELS}
        else:
            base = indexed(read(run / 'mvsec_original_geometry.json')['rows'], *key)
            stocks = {arm: indexed(read(run / arm / 'mvsec_geometry.json')['rows'], *key) for arm in ARMS}
            labels = dict.fromkeys(('original', *ARMS), None)
        methods, matches = {}, {}
        for arm, table in {'original': base, **stocks}.items():
            if table.keys() != base.keys() or len(table) != count:
                raise ValueError(f'{domain}/{arm}: geometry cohort changed')
            if domain != 'eventscape' and any(row['frames'] != base[k]['frames'] for k, row in table.items()):
                raise ValueError(f'{domain}/{arm}: source frames changed')
            matches[arm] = sum(row[support] == base[k][support] for k, row in table.items())
            label = labels[arm]
            measures = [row[label] if label else row for row in table.values()]
            methods[arm] = {metric: fmean(row[metric] for row in measures) for metric in GEOMETRY_METRICS}
        answer[domain] = dict(windows=count, matching_support_counts=matches, methods=methods)
    return answer


def verify_nvs(run, results):
    original = results / 'visibility_fusion/test_visibility'
    report = {}
    for domain, count in (('dsec', 21), ('eventscape', 463), ('mvsec', 72)):
        mvsec = domain == 'mvsec'
        name = 'mvsec.json' if mvsec else f'val_test_{domain}.json'
        key = ('flight', 'start') if mvsec else ('sequence', 'frame')
        base = indexed(read(original / name), *key)
        if len(base) != count:
            raise ValueError(f'{domain}: wrong baseline count')
        others = {arm: indexed(read(run / arm / ('mvsec_nvs.json' if mvsec else f'render/{name}')), *key)
                  for arm in ARMS}
        if mvsec:
            for arm, rows in others.items():
                if rows.keys() != base.keys() or any(row[field] != base[k][field] for k, row in rows.items()
                                                    for field in ('sources', 'target', 'query_raster_intrinsics')):
                    raise ValueError(f'{arm}: MVSEC cameras changed')
        report[domain] = compare({'average': base, **others}, ('matched', 'zero'))
        assert set(report[domain]['means']['average']['matched']) == set(IMAGE_METRICS)
    return report


def archive(run, backups, results, out):
    training = verify_training(run, backups)
    geometry = verify_geometry(run, results)
    nvs = verify_nvs(run, results)
    wide = summarize_wide(run, results / 'nvs_geometry_controls/dsec.json', results / 'dsec_wide_nvs/cameras.json')
    if wide != read(run / 'dsec_wide_comparison.json'):
        raise ValueError('Stored wide DSEC comparison failed replay')
    report = dict(training=training, geometry=geometry, nvs=nvs, dsec_wide=wide)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / out.name
        stage.mkdir()
        for name in ('evaluation_weights.json', 'dsec_geometry.json', 'eventscape_geometry.json',
                     'eventscape_original_geometry.json',
                     'mvsec_original_geometry.json'):
            copy2(run / name, stage / name)
        for arm in ARMS:
            for name in ('config.json', 'initial_adapter_sha256.txt', 'train.jsonl', 'val_000.json',
                         'val_001.json', 'mvsec_geometry.json', 'mvsec_nvs.json',
                         'render/config.json', 'render/val_test_dsec.json', 'render/val_test_eventscape.json',
                         'render/preview_test_dsec.png', 'render/preview_test_eventscape.png'):
                destination = stage / arm / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                copy2(run / arm / name, destination)
        (stage / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'backups', 'results', 'out'):
        parser.add_argument(name, type=Path)
    archive(**vars(parser.parse_args()))
