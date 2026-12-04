"""Recompute TUM-VIE paired metrics from the exported float render payload."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_inceventgs_pair import hash_file, query_in_method_frame, score_views, similarity
from image_metrics import PerceptualMetrics


@torch.inference_mode()
def audit(work, protocol_path, weight_path):
    protocol = json.loads(protocol_path.read_bytes())
    pair = json.loads((work / 'paired.json').read_bytes())
    inputs = work / 'upstream_fit_audit.json'
    fit = json.loads(inputs.read_bytes())
    payload = work / 'paired.npz'
    state_path = work / 'event_only/scene.pt'
    hashes = dict(protocol_sha256=hash_file(protocol_path), fit_audit_sha256=hash_file(inputs),
                  render_sha256=hash_file(payload), inc_weights_sha256=hash_file(state_path),
                  epf_weights_sha256=hash_file(weight_path))
    if any(pair[key] != checksum for key, checksum in hashes.items()):
        raise ValueError('Paired TUM-VIE inputs or render payload changed')
    targets = protocol['targets']
    if ([(row['frame'], row['timestamp_us']) for row in targets] !=
            [(row['frame'], row['timestamp_us']) for row in pair['results']]
            or pair['event_counts'] != [row['events'] for row in fit['packets']]
            or protocol['fit_frames'] != fit['frames']):
        raise ValueError('Fit intervals or target frame identities changed')
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if (state['config_sha256'] != fit['fit_config_sha256']
            or state['optimization_seconds'] != pair['metrics']['inceventgs']['seconds']):
        raise ValueError('IncEventGS checkpoint configuration or recorded timer disagrees')
    ids = [state['frames'].index(i) for i in range(1, len(fit['frames']))]
    if not np.array_equal(state['camera_to_world'][ids].numpy(), pair['metrics']['inceventgs']['source_poses']):
        raise ValueError('IncEventGS estimated source poses changed')
    query = np.asarray([row['visual_c2w_in_first_event'] for row in targets])
    reference = np.asarray(pair['source_poses'])
    score = PerceptualMetrics('cpu')
    methods = {}
    with np.load(payload, allow_pickle=False) as data:
        for target, row in zip(data['target'], targets, strict=True):
            if sha256(target).hexdigest() != row['target_gray_u8_sha256']:
                raise ValueError(f'Query {row["frame"]}: target pixels changed')
        target = torch.from_numpy(data['target'])
        for name, recorded in pair['metrics'].items():
            aligned_arm = pair['metrics'][recorded['query_alignment']]
            prediction = np.asarray(aligned_arm['source_poses'])
            scale, rotation, translation, errors = similarity(prediction, reference)
            query_in_arm = query_in_method_frame(query, rotation, translation, scale)
            saved_poses = [row['scores'][name]['query_in_model_frame'] for row in pair['results']]
            if not np.allclose(query_in_arm, saved_poses, rtol=0, atol=1e-12):
                raise ValueError(f'{name}: query changed under the fit-only alignment')
            if name != 'epf_zero' and abs(float(np.sqrt(np.mean(errors**2))) - recorded['ate_m']) > 1e-12:
                raise ValueError(f'{name}: source ATE changed')
            rows, means, _, _ = score_views(torch.from_numpy(data[name]), target, score)
            checks = [(means, recorded['scores'])]
            checks.extend((row, original['scores'][name])
                          for row, original in zip(rows, pair['results'], strict=True))
            error = max(abs(value-expected[mode][metric]) for current, expected in checks
                        for mode, fields in current.items() for metric, value in fields.items())
            if error > 2e-4:
                raise ValueError(f'{name}: CPU render metric replay differs by {error:g}')
            methods[name] = dict(metrics=means, max_absolute_error=error)
    return dict(**hashes, fit_frames=len(fit['frames']), event_intervals=len(fit['packets']),
                fit_events=sum(pair['event_counts']), targets=len(targets), cpu_methods=methods)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'protocol', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = audit(args.work, args.protocol, args.weights)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
