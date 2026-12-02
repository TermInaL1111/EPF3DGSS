"""Compare real motion coverage and joint step supervision at equal training budgets."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dvlt.metric.pose import rotation_angle
from scripts.collect_motion_readout import digest, load
from scripts.collect_mvsec_motion import motion_class
from scripts.fit_motion_readout import angle_scores, train, trajectory


def evaluate(rows, features, reference, estimates, lengths):
    orientation = rotation_angle(reference[:, :3, :3], features[:, 0, 5:14].reshape(-1, 3, 3))
    actual = reference[:, :3, 3]
    actual_length = actual.norm(dim=-1)
    unit = F.normalize(actual, dim=-1)
    split = [(r['domain'], r['split']) for r in rows]
    subsets = {
        'eventscape_val': torch.tensor([key == ('eventscape', 'val') for key in split]),
        'mvsec_test': torch.tensor([key == ('mvsec', 'test') for key in split]),
        'dsec_strict': torch.tensor([key == ('dsec', 'test') for key in split]),
        'replica_test': torch.tensor([key == ('replica', 'test') for key in split]),
    }
    native_motion = [motion_class(t) for t in actual.numpy()]
    subsets['mvsec_test_side_or_back'] = subsets['mvsec_test'] & torch.tensor(
        [label in ('lateral', 'backward') for label in native_motion])
    subsets['replica_side_or_back'] = subsets['replica_test'] & torch.tensor(
        [label in ('lateral', 'backward') for label in native_motion])
    summary = {}
    for subset, group in subsets.items():
        mask = group & (actual_length >= (.001 if subset.startswith('replica') else .01))
        log_truth = actual_length[mask].log()
        summary[subset] = {}
        for name, direction in estimates.items():
            predicted = lengths.get(name, features[:, 0, 1].exp())
            residual = (predicted[mask].log() - log_truth).abs()
            summary[subset][name] = {
                **angle_scores(direction[:, 0], unit, orientation, mask),
                'step_abslog_median': float(residual.quantile(.5)),
                'step_absrel_mean': float(((predicted[mask] - actual_length[mask]).abs() / actual_length[mask]).mean()),
            }
    return summary


def study(args):
    base = load(args.base_features)
    mvsec = load(args.mvsec_features)
    if base['weights_sha256'] != mvsec['weights_sha256']:
        raise ValueError('Motion features must use identical frozen weights')
    rows = base['rows'] + mvsec['rows']
    features = torch.tensor([row['features'] for row in rows])
    poses = torch.tensor([row['reference_c2w'] for row in rows])
    motions = torch.stack((poses, torch.linalg.inv(poses)), dim=1)[:, :, :3, 3]
    truth = F.normalize(motions, dim=-1)
    distance = motions[:, 0].norm(dim=-1)
    valid = distance >= .01
    args.out.mkdir(parents=True, exist_ok=False)
    estimates = {'frozen_raw': features[..., 2:5]}
    lengths, cohorts, checkpoints = {}, {}, {}
    for name, extra_domain in (('driving_cycle', 'eventscape'), ('mvsec_cycle', 'mvsec'), ('mvsec_joint', 'mvsec')):
        train_mask = torch.tensor([r['split'] == 'train' and r['domain'] in ('dsec', extra_domain) for r in rows])
        if int(train_mask.sum()) != 272:
            raise ValueError('Training pair counts must match across source domains')
        step_target = distance[train_mask].clamp_min(.01).log() if name == 'mvsec_joint' else None
        model = train(features[train_mask], truth[train_mask], valid[train_mask], 'paired_cycle',
                      args.steps, args.seed, step_targets=step_target)
        with torch.no_grad():
            direction, step_residual = model.predict(features)
            estimates[name] = direction
            if step_residual is not None:
                lengths[name] = (features[:, 0, 1] + step_residual[:, 0]).clamp(-9, 6).exp()
        cohorts[name] = [[r['domain'], r['sequence'], *r['frames']] for r, keep in zip(rows, train_mask, strict=True) if keep]
        path = args.out / f'{name}.pt'
        torch.save(dict(model=model.state_dict(), steps=args.steps, seed=args.seed,
                        geometry_sha256=base['weights_sha256'], training_pairs=cohorts[name]), path)
        checkpoints[name] = digest(path)
    scores = evaluate(rows, features, poses, estimates, lengths)
    replica = [i for i, row in enumerate(rows) if row['domain'] == 'replica']
    # Compare learned directions holding 18-view lengths fixed, then use learned lengths.
    replica_estimates = {arm: unit[replica] for arm, unit in estimates.items()}
    replica_estimates['mvsec_joint_direction_and_step'] = replica_estimates['mvsec_joint']
    reconstruction = trajectory([rows[i] for i in replica], replica_estimates, args.replica,
                                {'mvsec_joint_direction_and_step': lengths['mvsec_joint'][replica]})
    return dict(steps=args.steps, seed=args.seed, checkpoints_sha256=checkpoints,
                feature_shas={'driving': digest(args.base_features), 'mvsec': digest(args.mvsec_features)},
                reference_motion_coverage=mvsec['motion_coverage'], training_cohorts=cohorts,
                evaluated_pairs=dict(Counter(f'{r["domain"]}_{r["split"]}' for r in rows)),
                results=scores, replica_trajectory=reconstruction)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base_features', 'mvsec_features', 'replica', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    result = study(args)
    with (args.out / 'comparison.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
