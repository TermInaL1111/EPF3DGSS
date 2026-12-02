"""Fit matched-step translation readouts with ordered and paired source views."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dvlt.metric.pose import calculate_auc, rotation_angle
from scripts.diagnose_replica_translation import local_steps
from scripts.review_inceventgs_archive import sim3_errors


ARMS = ('forward_only', 'paired', 'paired_cycle')


class ResidualDirection(nn.Module):
    def __init__(self, width, predict_step=False):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('std', torch.ones(width))
        self.step = nn.Linear(32, 1) if predict_step else None
        if self.step is not None:
            nn.init.zeros_(self.step.weight)
            nn.init.zeros_(self.step.bias)

    def predict(self, features):
        standardized = ((features - self.mean) / self.std).clamp(-8, 8)
        hidden = self.mlp[1](self.mlp[0](standardized))
        direction = F.normalize(features[..., 2:5] + self.mlp[2](hidden), dim=-1, eps=1e-8)
        step_residual = self.step(hidden).squeeze(-1) if self.step is not None else None
        return direction, step_residual

    def forward(self, features):
        return self.predict(features)[0]


def train(features, truth, valid, arm, steps, seed, *, step_targets=None):
    torch.manual_seed(seed)
    model = ResidualDirection(features.shape[-1], predict_step=step_targets is not None)
    model.mean.copy_(features[:, 0].mean(0))
    model.std.copy_(features[:, 0].std(0, unbiased=False).clamp_min(.03))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        index = torch.randint(len(features), (32,), generator=generator)
        x, y, support = features[index], truth[index], valid[index]
        if arm == 'forward_only':
            x, y = x[:, [0, 0]], y[:, [0, 0]]
        estimate, step_residual = model.predict(x)
        losses = (1 - (estimate * y).sum(-1)).mean(-1)
        if arm == 'paired_cycle':
            rotation = x[:, 0, 5:14].reshape(-1, 3, 3)
            reversed_direction = (rotation @ estimate[:, 1, :, None]).squeeze(-1)
            losses = losses + .25 * (1 + (estimate[:, 0] * reversed_direction).sum(-1))
        if step_targets is not None:
            log_step = x[..., 1] + step_residual
            losses = losses + .25 * F.smooth_l1_loss(
                log_step, step_targets[index, None].expand_as(log_step), reduction='none').mean(-1)
        loss = losses[support].sum() / support.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    return model.eval()


def angle_scores(unit, truth, relative_rotation, valid):
    error = (unit * truth).sum(-1).clamp(-1, 1).acos().rad2deg()
    angles, rotations = error[valid], relative_rotation[valid]
    return dict(pairs=int(valid.sum()), signed_median_deg=float(angles.quantile(.5)),
                reversed=int((angles > 90).sum()),
                auc20=float(calculate_auc(rotations, torch.minimum(angles, 180 - angles), 20)),
                angles_deg=angles.tolist())


def trajectory(rows, directions, root, step_predictions=None):
    report = {}
    for name in sorted({r['sequence'] for r in rows}):
        trajectory = json.loads((root / name / 'results.json').read_text())['trajectory']
        predicted = np.asarray(trajectory['predicted_c2w'])
        reference = np.asarray(trajectory['reference_c2w'])
        frames = trajectory['frames']
        keys = [(i, r['frames']) for i, r in enumerate(rows) if r['sequence'] == name]
        if [pair for _, pair in keys] != [list(pair) for pair in zip(frames[:-1], frames[1:])]:
            raise ValueError(f'Partial or reordered trajectory at {name}')
        rotations, _, lengths = local_steps(predicted)
        metrics = {'reference_baseline_18view': dict(ate_m=trajectory['ate_m'])}
        for arm, units in directions.items():
            pair_indices = [i for i, _ in keys]
            used_lengths = lengths
            if step_predictions is not None and arm in step_predictions:
                used_lengths = step_predictions[arm][pair_indices].numpy()
            local = units[pair_indices, 0].numpy() * used_lengths[:, None]
            increments = np.einsum('fij,fj->fi', rotations, local)
            centers = predicted[0, :3, 3] + np.vstack((np.zeros(3), increments.cumsum(axis=0)))
            errors, _ = sim3_errors(centers, reference[:, :3, 3])
            metrics[arm] = dict(ate_m=float(np.sqrt(np.square(errors).mean())), centers=centers.tolist())
        report[name] = metrics
    return dict(scenes=report, mean_ate_m={arm: fmean(row[arm]['ate_m'] for row in report.values())
                                          for arm in next(iter(report.values()))})


@torch.no_grad()
def score_folds(rows, directions, truth, motion, rotation_error):
    cohorts = (('dsec', 'train'), ('eventscape', 'train'), ('eventscape', 'val'),
               ('dsec', 'test'), ('replica', 'test'))
    scores = {}
    for domain, split in cohorts:
        group = torch.tensor([(r['domain'], r['split']) == (domain, split) for r in rows])
        valid = motion[:, 0].norm(dim=-1) >= .01
        if domain == 'replica':
            valid = motion[:, 0].norm(dim=-1) >= .001
        mask = group & valid
        if not mask.any():
            raise ValueError(f'Empty reporting cohort at {domain}/{split}')
        truth_forward = motion[:, 0]
        nonforward = (truth_forward[:, 2] < 0) | (truth_forward[:, :2].norm(dim=-1) > truth_forward[:, 2].abs())
        subsets = {'time_forward': (0, mask), 'time_inverse': (1, mask),
                   'observed_nonforward': (0, mask & nonforward)}
        scores[f'{domain}_{split}'] = {
            sub: {arm: angle_scores(unit[:, order], truth[:, order], rotation_error[:, order], take)
                  for arm, unit in directions.items()}
            for sub, (order, take) in subsets.items() if take.any()}
    return scores


def study(args):
    with args.cache.open('rb') as stream:
        features_hash = file_digest(stream, 'sha256').hexdigest()
    source = json.loads(args.cache.read_text())
    rows = source['rows']
    unique = {(r['domain'], r['sequence'], *r['frames']) for r in rows}
    if len(unique) != len(rows):
        raise ValueError('Repeated or overlapping motion pairs')
    features = torch.tensor([r['features'] for r in rows])
    poses = torch.tensor([r['reference_c2w'] for r in rows])
    both = torch.stack((poses, torch.linalg.inv(poses)), dim=1)
    motion = both[:, :, :3, 3]
    valid = motion[:, 0].norm(dim=-1) >= .01
    truth = F.normalize(motion, dim=-1)
    rotation_error = rotation_angle(both[:, :, :3, :3].reshape(-1, 3, 3),
                                    features[..., 5:14].reshape(-1, 3, 3)).reshape(-1, 2)
    training = torch.tensor([r['split'] == 'train' for r in rows])
    directions = {'frozen_raw': features[..., 2:5]}
    checkpoints = {}
    args.out.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        model = train(features[training], truth[training], valid[training], arm, args.steps, args.seed)
        with torch.no_grad():
            directions[arm] = model(features)
        checkpoint = args.out / f'{arm}.pt'
        torch.save(dict(model=model.state_dict(), steps=args.steps, seed=args.seed, mode=arm,
                        training_dataset_sha256=features_hash, frozen_weights_sha256=source['weights_sha256']),
                   checkpoint)
        with checkpoint.open('rb') as stream:
            checkpoints[arm] = file_digest(stream, 'sha256').hexdigest()
    replica = [i for i, r in enumerate(rows) if r['domain'] == 'replica']
    return dict(steps=args.steps, seed=args.seed, features_sha256=features_hash,
                geometry_sha256=source['weights_sha256'], checkpoints_sha256=checkpoints,
                pair_ids=[[r['domain'], r['split'], r['sequence'], *r['frames']] for r in rows],
                training_pairs=int(training.sum()), results=score_folds(rows, directions, truth, motion, rotation_error),
                replica_trajectory=trajectory([rows[i] for i in replica],
                                              {arm: unit[replica] for arm, unit in directions.items()}, args.replica))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'replica', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    result = study(args)
    with (args.out / 'comparison.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
