"""Pair native 224/504 ray-head runs using the fixed short and long validation sets."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from audit_nvs_504 import METRICS, ROOT, digest, index, read, scores
from audit_ray_heads import WORK
from summarize_depth_gauge import frames


LOW = WORK.parent / 'ray_heads_224_1209'
ARMS = ('control', 'plane', 'gray', 'supervised')
GROUPS = ('dsec', 'eventscape', 'wide', '60')
WIDE_MANIFEST = WORK.parent / 'dsec_wide_nvs/cameras.json'


def schedule(folder, partial):
    log = (folder / 'train.jsonl').read_text()
    if partial and not log.endswith('\n'):
        log = log.rpartition('\n')[0]
    rows = map(json.loads, log.splitlines())
    return [(r['step'], r['sequence'], r['frame']) for r in rows]


def short_queries(folder, name, count):
    rows = index(read(folder / name), count)
    queries = {}
    for (sequence, frame), row in rows.items():
        # Older 224 control and plane records omit these two redundant fields.
        sources = [frame, frame + 2]
        target = frame + 4
        assert row.get('sources', sources) == sources and row.get('target', target) == target
        queries[(sequence, tuple(sources), target)] = row
    return rows, queries.keys()


def audit_pair(arm, preflight=False):
    folders = [root / f'{arm}_train' for root in (LOW, WORK)]
    configs = [read(folder / 'config.json') for folder in folders]
    lo, hi = configs
    assert {k for k in lo.keys() | hi.keys() if lo.get(k) != hi.get(k)} == {'out', 'image_size'}
    assert lo['steps'] == 12000 and lo['seed'] == 11 and lo['target_offset'] == 4
    assert lo['geometry'] == 'predicted' and lo['known_source_intrinsics'] and lo['validation_only']
    assert lo['lpips'] and not lo.get('reference_sources')
    assert read(folders[0] / 'initial_parameters.json') == read(folders[1] / 'initial_parameters.json')
    inputs = [(root / f'{arm}.inputs.sha256').read_text() for root in (LOW, WORK)]
    assert inputs[0] == inputs[1]
    expected_paths = {Path(lo['geometry_checkpoint'])}
    expected_paths.update(Path(lo[camera]) / f'{split}.json'
                          for camera in ('dsec_temporal_cameras', 'eventscape_cameras')
                          for split in ('train', 'val', 'test'))
    hashes = {}
    for line in inputs[0].splitlines():
        sha, filename = line.split(maxsplit=1)
        path = Path(filename)
        assert path not in hashes and digest(path) == sha
        hashes[path] = sha
    assert hashes.keys() == expected_paths

    low_order, high_order = [schedule(folder, preflight) for folder in folders]
    assert low_order == high_order[:len(low_order)]
    assert [r[0] for r in low_order] == list(range(1, len(low_order) + 1))
    assert preflight or len(low_order) == len(high_order) == 12000
    assert all(sequence in lo['train'] and sequence not in lo['val'] for _, sequence, _ in low_order)
    scales = [read(folder / 'scale_initialization.json') for folder in folders]
    scale_frames = [[(r['sequence'], r['frame']) for r in item['training_frames']] for item in scales]
    assert scale_frames[0] == scale_frames[1] and scale_frames[0]
    assert all(s in lo['train'] and s not in lo['val'] for s, _ in scale_frames[0])

    _, fixed_short = short_queries(ROOT / 'visibility_train', 'val_012000.json', 144)
    fixed_wide_report = read(ROOT / 'wide_controls/504_validation.json')
    fixed_wide = {frames(row) for row in fixed_wide_report['results']}
    assert len(fixed_wide) == 72
    camera_sha = digest(WIDE_MANIFEST)
    assert camera_sha == fixed_wide_report['camera_manifest_sha256']
    geometry = None
    if not preflight:
        geometry = torch.load(lo['geometry_checkpoint'], map_location='cpu', weights_only=True)['model']
    rows = {}
    for width, folder, config, scale in zip((224, 504), folders, configs, scales, strict=True):
        assert config.get('image_size', 224) == width and Path(config['out']) == folder
        assert math.isfinite(scale['scale']) and scale['scale'] > 0
        result = {'scale': scale['scale'], 'geometry_input_wh': [width, width * 3 // 4]}
        rows[str(width)] = result
        if preflight:
            short_path = folder / 'val_000000.json'
            if short_path.is_file():
                _, queries = short_queries(folder, short_path.name, 144)
                assert queries == fixed_short
            continue

        weight = folder / 'step_012000.pt'
        checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
        assert checkpoint['step'] == 12000 and checkpoint['head'] == config['head']
        assert checkpoint.get('image_size', 224) == width
        assert all(torch.equal(v, checkpoint['model'][k]) for k, v in geometry.items())
        assert math.isclose(checkpoint['model']['log_metric_scale'].exp().item(), scale['scale'], rel_tol=1e-6)
        short, queries = short_queries(folder, 'val_012000.json', 144)
        assert queries == fixed_short
        wide = read(folder / 'wide.json')
        assert wide['method'] == 'epf' and wide['camera_manifest_sha256'] == camera_sha
        assert wide['weights_sha256'] == digest(weight)
        wide_rows = {frames(row): row for row in wide['results']}
        assert wide_rows.keys() == fixed_wide and len(wide['results']) == len(fixed_wide)
        assert all(row.get('input_image_size', [168, 224]) == [width * 3 // 4, width]
                   for row in wide['results'])
        result['sha256'] = wide['weights_sha256']
        for domain, count in (('dsec', 27), ('eventscape', 117)):
            subset = {k: v for k, v in short.items() if k[0].startswith('Town') == (domain == 'eventscape')}
            assert len(subset) == count
            result[domain] = scores(subset)
        for group, offset in (('wide', None), ('60', 60)):
            subset = [r for k, r in wide_rows.items() if offset is None or k[-1] == offset]
            assert len(subset) == (72 if offset is None else 18)
            result[group] = {
                mode: {key: fmean(r['scores'][label][key] for r in subset) for key in METRICS}
                for mode, label in (('matched', 'epf_predicted'), ('zero', 'epf_zero'))
            }
    rows['protocol'] = {
        'training_steps_compared': len(low_order),
        'training_windows_seen': len({(seq, frame) for _, seq, frame in low_order}),
        'scale_frames': [list(frame) for frame in scale_frames[0]],
        'inputs_sha256': inputs[0].splitlines(),
        'wide_camera_manifest_sha256': camera_sha,
        'wide_event_window_us': read(WIDE_MANIFEST)['event_window_us'],
        'validation_render_and_score_wh': [640, 480],
        'short_source_offsets': [0, 2],
        'short_query_offset': 4,
        'short_dsec_event_window_us': 50000,
        'short_eventscape_event_window': 'published bounds per source frame',
        'event_grid_chw': [5, 480, 640],
        'score_metrics': 'per-window PSNR, valid 11x11 Gaussian SSIM and VGG LPIPS on normalized grayscale',
    }
    return rows


def audit(preflight=False, arm=None):
    torch.set_num_threads(4)
    result = {name: audit_pair(name, preflight) for name in ((arm,) if arm else ARMS)}
    if preflight or arm:
        return result
    for name, rows in result.items():
        ref = 'control' if name in ('control', 'plane') else 'plane'
        delta = {key: rows['224'][key]['matched']['psnr'] - result[ref]['224'][key]['matched']['psnr']
                 for key in GROUPS}
        rows.update(reference224=ref, gains224=delta, selected224=min(delta.values()) >= -.02 and
                    max(delta[key] for key in GROUPS[:3]) >= .05)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Check the observed training prefix and shared inputs')
    parser.add_argument('--arm', choices=ARMS, help='Audit one finished pair before cross-arm selection')
    args = parser.parse_args()
    print(json.dumps(audit(args.preflight, args.arm), indent=2, allow_nan=False))
