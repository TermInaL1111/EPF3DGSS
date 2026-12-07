"""Audit resolution transfer, the 144 fixed validation windows and slide 13."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import torch

ROOT = Path('/data/userwj/epf-runs/nvs_504_1207')
RESULTS = Path('results')
METRICS = ('psnr', 'ssim', 'lpips_vgg')
ARMS = ('short', 'visibility')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def index(rows, count):
    data = {(r['sequence'], r['frame']): r for r in rows}
    if len(rows) != count or len(data) != count:
        raise ValueError(f'Expected {count} unique windows')
    return data


def means(rows, prefix=''):
    return {m: fmean(r[prefix + m] for r in rows) for m in METRICS}


def scores(data):
    return {key: means(data.values(), key + '_') for key in ('matched', 'zero')}


def audit(arm, smoke):
    folder = ROOT / (arm + ('_smoke' if smoke else '_train'))
    config = read(folder / 'config.json')
    step = 24 if smoke else 12000
    count = 4 if smoke else 144
    path = folder / f'step_{step:06}.pt'
    base = Path(config['init_head'])
    def load(p):
        return torch.load(p, map_location='cpu', weights_only=True)
    head, orig = load(path), load(base)
    assert head['step'] == step and head['image_size'] == 504 and head['head'] == orig['head']
    assert config['validation_only'] and config['refit_training_scale']
    assert bool(config.get('reference_sources')) == bool(config.get('target_pixel_centers')) == (arm == 'short')
    assert bool(config.get('known_source_intrinsics')) == (arm == 'visibility')
    assert head['model'].keys() == orig['model'].keys()
    changed = {k.split('.')[0] for k, v in head['model'].items() if not torch.equal(v, orig['model'][k])}
    assert 'gs_head' in changed and changed <= {'gs_head','field_features','geometry_features','log_metric_scale'}
    scale = read(folder / 'scale_initialization.json')
    assert all(r['sequence'] in config['train'] and r['sequence'] not in config['val'] for r in scale['training_frames'])
    for line in folder.with_suffix('.sha256').read_text().splitlines():
        sha, name = line.split()
        assert digest(Path(name)) == sha
    final = index(read(folder / f'val_{step:06}.json'), count)
    report = dict(head_sha256=digest(path), init_sha256=digest(base), changed=sorted(changed),
                  geometry_sha256=digest(Path(config['geometry_checkpoint'])), scale=scale['scale'], windows=count)
    cases = {'refit504': folder / 'val_000000.json', 'adapted504': folder / f'val_{step:06}.json'}
    if smoke:
        cases['replay'] = ROOT / f'{arm}_replay/val_000000.json'
    else:
        for width in (224,504):
            cases[f'base{width}'] = ROOT / f'{arm}_base{width}/val_000000.json'
    for label, source in cases.items():
        data = index(read(source), count)
        assert data.keys() == final.keys()
        report[label] = scores(data)
        if label == 'replay':
            error = max(abs(data[i][key]-final[i][key]) for i in data for key in ('matched_psnr','zero_psnr'))
            assert error < .002
            report['max_replay_error_db'] = error
        if label == 'base224':
            for domain in ('dsec','eventscape'):
                keys = [i for i in data if i[0].startswith('Town') == (domain == 'eventscape')]
                delta = [final[i]['matched_psnr'] - data[i]['matched_psnr'] for i in keys]
                report[domain] = dict(windows=len(keys), mean_delta_db=fmean(delta), improved=sum(d>0 for d in delta),
                                      base224=scores({i:data[i] for i in keys}), adapted504=scores({i:final[i] for i in keys}))
    return report


def scratch(holdout=False):
    dirs = [ROOT / f'scratch{width}' for width in (224,504)]
    configs = [read(d / 'config.json') for d in dirs]
    for width, config in zip((224,504),configs):
        assert config.pop('image_size',224) == width and not config.get('init_head')
        config.pop('out')
        assert config['steps'] == 12000 and config['validation_only'] and config['known_source_intrinsics']
    assert configs[0] == configs[1]
    hashes = [read(d / 'initial_parameters.json') for d in dirs]
    assert hashes[0] == hashes[1] and any(k.startswith('gs_head.') for k in hashes[0])
    def order(d):
        rows = [json.loads(line) for line in (d / 'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1,12001))
        return [(r['sequence'],r['frame']) for r in rows]
    assert order(dirs[0]) == order(dirs[1])
    scales = [read(d / 'scale_initialization.json') for d in dirs]
    ids = [[(r['sequence'],r['frame']) for r in scale['training_frames']] for scale in scales]
    assert ids[0] == ids[1] and all(seq in configs[0]['train'] for seq,_ in ids[0])
    records = [index(read(d / 'val_012000.json'),144) for d in dirs]
    assert records[0].keys() == records[1].keys()
    results = dict(initial_parameters_sha256=digest(dirs[0] / 'initial_parameters.json'),
                   training_steps=12000, validation_windows=144,
                   checkpoints={d.name:dict(scale=c['scale'],sha256=digest(d / 'step_012000.pt'))
                                for d,c in zip(dirs,scales,strict=True)})
    results['validation'] = {
        domain: compare_resolutions(records, [i for i in records[0] if i[0].startswith('Town') == (domain == 'eventscape')])
        for domain in ('dsec', 'eventscape')
    }
    if holdout:
        results['holdout'] = {}
        for width, d in zip((224,504),dirs,strict=True):
            cfg = read(ROOT / f'visibility_scratch{width}/config.json')
            assert Path(cfg['init_head']) == d / 'step_012000.pt'
            assert cfg.get('image_size',224) == width and cfg['known_source_intrinsics'] and not cfg['steps']
        for domain, count in [('dsec',21), ('eventscape',463)]:
            baseline = index(read(RESULTS / f'external_nvs/epf_pixel_centers_{domain}.json'), count)
            rows = [index(read(ROOT / f'visibility_scratch{width}/val_test_{domain}.json'), count) for width in (224,504)]
            assert rows[0].keys() == rows[1].keys() == baseline.keys()
            assert all(seq not in configs[0]['train'] and seq not in configs[0]['val'] for seq, _ in baseline)
            results['holdout'][domain] = compare_resolutions(rows, baseline)
    return results


def compare_resolutions(records, keys):
    a,b = records
    return dict(windows=len(keys),
                scores_224=scores({i:a[i] for i in keys}), scores_504=scores({i:b[i] for i in keys}),
                delta={input_type:{m:fmean(b[i][input_type+'_'+m]-a[i][input_type+'_'+m] for i in keys)
                                   for m in METRICS} for input_type in ('matched','zero')},
                improved=sum(b[i]['matched_psnr'] > a[i]['matched_psnr'] for i in keys))


def page():
    table = {}
    external = RESULTS / 'external_nvs'
    ref = read(external / 'pixel_center_comparison.json')
    scenes = read(RESULTS / 'inceventgs_local/benchmark_comparison.json')['scenes']
    config = read(ROOT / 'visibility_train/config.json')
    train_sequences, validation_sequences = set(config['train']), set(config['val'])
    for domain, count in [('dsec',21), ('eventscape',463)]:
        baseline = index(read(external / f'epf_pixel_centers_{domain}.json'),count)
        short = {'EvGGS': ref[domain]['evggs']}
        for label, phase in [('224','test224'),('504','test')]:
            data = index(read(ROOT / f'short_{phase}/val_test_{domain}.json'),count)
            assert data.keys() == baseline.keys()
            if label == '224':
                for metric in METRICS:
                    assert abs(means(data.values(),'matched_')[metric]-ref[domain]['aligned'][metric]) < .002
            short[label] = scores(data)
        table[domain] = {'short': short, 'common_scene_split': {}, 'mapping_seconds': {}}
        for mode in ('direct','log_affine'):
            group = {}
            for width in ('224','504'):
                rows = []
                sequence_disjoint = []
                for scene, info in scenes.items():
                    if info['dataset'] != domain:
                        continue
                    new = read(ROOT / f'pairs{width}/{scene}.json')
                    old = read(ROOT.parent / f'inceventgs/{scene}_holdout14/paired.json')
                    for key in ('fit_event_sha256','fit_event_count','fit_frames','inc_checkpoint_sha256','query_intrinsics','query_image_size'):
                        assert new[key] == old[key], (scene,key)
                    assert len(new['fit_frames']) == 14 and len(new['results']) == 4
                    assert new['sequence'] not in train_sequences
                    in_validation = new['sequence'] in validation_sequences
                    table[domain]['common_scene_split'][scene] = 'validation' if in_validation else 'test'
                    table[domain]['mapping_seconds'].setdefault(width, {})[scene] = {
                        name: new['metrics'][name]['seconds'] for name in ('epf', 'inceventgs')}
                    for x,y in zip(new['results'],old['results'],strict=True):
                        assert x['frame_id'] == y['frame_id'] and x['query_c2w'] == y['query_c2w']
                        assert x['scores']['epf_zero']['query_in_model_frame'] == x['scores']['epf']['query_in_model_frame']
                        for name in (['inceventgs','epf'] if width=='224' else ['inceventgs']):
                            assert abs(x['scores'][name][mode]['psnr']-y['scores'][name][mode]['psnr']) < .01
                        rows.append(x['scores'])
                        if not in_validation:
                            sequence_disjoint.append(x['scores'])
                assert len(rows) == 8
                group['IncEventGS'] = means([r['inceventgs'][mode] for r in rows])
                group[width] = {k:means([r[n][mode] for r in rows]) for k,n in [('matched','epf'),('zero','epf_zero')]}
                group.setdefault('outside_train_and_validation', {})[width] = {
                    'queries': len(sequence_disjoint),
                    **{name: means([r[name][mode] for r in sequence_disjoint])
                       for name in ('inceventgs', 'epf', 'epf_zero')}
                }
            table[domain][mode] = group
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['smoke','validation','page','scratch','scratch-holdout'])
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.stage == 'page':
        result = page()
    elif args.stage in ('scratch', 'scratch-holdout'):
        result = scratch(holdout=args.stage == 'scratch-holdout')
    else:
        result = {a:audit(a,args.stage=='smoke') for a in ([args.arm] if args.arm else ARMS)}
    print(json.dumps(result,indent=2,allow_nan=False))
