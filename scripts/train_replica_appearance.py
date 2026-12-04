"""Adapt EPF's Gaussian appearance on Replica scenes disjoint from validation and test."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml

from dsec_data import camera_matrix, resize_intrinsics
from evaluate_replica_epf import digest, render_replica_view, replica_voxel
from event_dvlt import EventDVLT, load_scene_weights
from image_metrics import gray_metrics


class ReplicaTrainingScene:
    def __init__(self, root, config):
        self.images = sorted((root / 'images').glob('*.jpg'))
        self.timing = np.loadtxt(root / 'poses_ts.txt')
        self.poses = np.loadtxt(root / 'traj.txt').reshape(-1, 4, 4)
        self.events = np.load(root / 'event_threshold_0.1/gray_events_data.npy', mmap_mode='r')
        cam = yaml.safe_load(config.read_bytes())['cam']
        self.size = cam['W'], cam['H']
        native = camera_matrix([cam[key] for key in ('fx', 'fy', 'cx', 'cy')])
        self.source_k = torch.as_tensor(resize_intrinsics(native, self.size, (224, 168)), device='cuda',
                                        dtype=torch.float32)[None, None].expand(1, 2, 3, 3)
        native[:2, 2] += .5
        self.query_k = torch.as_tensor(native, device='cuda', dtype=torch.float32)[None]
        if (len(self.images) != len(self.timing) or len(self.poses) != len(self.timing)
                or not np.all(np.diff(self.timing) > 0) or self.events.ndim != 2 or self.events.shape[1] != 4):
            raise ValueError(f'{root.name}: images, poses or source event format changed')
        self.targets = [frame for frame in range(3, len(self.images) - 1, 2)
                        if self.timing[frame - 1] - .05 >= self.events[0, 2]
                        and self.timing[frame + 1] <= self.events[-1, 2]]
        if not self.targets:
            raise ValueError(f'{root.name}: no complete training windows')

    @lru_cache(maxsize=48)
    def voxel(self, frame):
        return replica_voxel(self.events, float(self.timing[frame]), self.size, float(self.timing[0]))

    def sample(self, frame):
        gray = cv2.imread(str(self.images[frame]), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape[::-1] != self.size:
            raise ValueError(f'Could not decode Replica target {self.images[frame]}')
        voxel = torch.stack([self.voxel(frame - 1), self.voxel(frame + 1)])[None].cuda()
        query = np.linalg.solve(self.poses[frame - 1], self.poses[frame])
        return voxel, torch.as_tensor(query, device='cuda', dtype=torch.float32)[None], torch.from_numpy(gray).cuda() / 255


def local_contrast_loss(prediction, target):
    """Match signed local detail after log-intensity normalization at two scales."""
    images = torch.stack((prediction.float(), target.float())).clamp_min(0)
    log_gray = (images.pow(2.2) + .1).log()[:, None]
    losses = []
    for scale in (1, 4):
        signal = torch.nn.functional.avg_pool2d(log_gray, scale)
        local = torch.nn.functional.avg_pool2d(signal, 9, stride=1, padding=4, count_include_pad=False)
        detail = signal - local
        rms = (detail.square().mean(dim=(-2,-1), keepdim=True) + .02**2).sqrt()
        pred, truth = (detail/rms).unbind()
        losses.append((pred-truth).abs().mean())
    return torch.stack(losses).mean()


def train(args):
    split = json.loads(args.split.read_text())
    groups = [split[name] for name in ('train', 'validation', 'test')]
    if [len(group) for group in groups] != [3, 1, 1] or len(set(sum(groups, []))) != 5:
        raise ValueError('The Replica adaptation needs disjoint training, validation, and test scenes')
    torch.manual_seed(split['seed'])
    generator = torch.Generator().manual_seed(split['seed'])
    base = torch.load(args.base, map_location='cpu', weights_only=True)
    base_hash = digest(args.base)
    if base_hash != split['source_checkpoint_sha256'] or base.get('replica_adaptation'):
        raise ValueError('Expected the lock-recorded zero-shot checkpoint')
    model = EventDVLT(args.assets).cuda().eval()
    recurrence, use_f3 = load_scene_weights(model, base)
    if use_f3 or recurrence != 16:
        raise ValueError('Expected the 16-step event-only scene model')
    model.requires_grad_(False)
    prefix = 'gs_head.color_head.' if args.arm in ('color', 'contrast') else 'gs_head.'
    mutable = {name: param.requires_grad_() for name, param in model.named_parameters() if name.startswith(prefix)}
    if not mutable or not mutable.keys() <= base['model'].keys():
        raise ValueError('The Gaussian head is absent from the archived model')
    optimizer = torch.optim.AdamW(mutable.values(), lr=split['learning_rate'])
    scenes = {name: ReplicaTrainingScene(args.data / name, args.configs / f'replica_{name}.yaml')
              for name in split['train']}
    examples = [(name, frame) for name, scene in scenes.items() for frame in scene.targets]
    field = torch.zeros((1, 2, 32, 96, 128), device='cuda')
    args.output.mkdir(parents=True, exist_ok=False)
    split_hash = digest(args.split)
    record = dict(arm=args.arm, split_sha256=split_hash, base_sha256=base_hash)
    config = dict(**record, steps=args.steps, recurrent_steps=recurrence,
                  train_windows_by_scene={name: len(scene.targets) for name, scene in scenes.items()},
                  trainable_parameters=list(mutable))
    if args.arm == 'contrast':
        config.update(detail_weight=.15, detail_scales=[1, 4], detail_window=9, detail_floor=.02)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2) + '\n')
    started = perf_counter()
    with (args.output / 'train.jsonl').open('x', buffering=1) as log:
        for step in range(1, args.steps + 1):
            offset = (step - 1) % len(examples)
            if offset == 0:
                order = torch.randperm(len(examples), generator=generator).tolist()
            name, frame = examples[order[offset]]
            scene = scenes[name]
            voxel, query, truth = scene.sample(frame)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                cloud = model(voxel, field, steps=recurrence, source_cameras=(scene.source_k, None))
            prediction = render_replica_view(cloud, query, scene.query_k, scene.size)
            _, ssim = gray_metrics(prediction[None], truth[None])
            l1 = (prediction - truth).abs().mean()
            loss = .85 * l1 + .15 * (1 - ssim.mean())
            if args.arm == 'contrast':
                loss = loss + config['detail_weight'] * local_contrast_loss(prediction, truth)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(mutable.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step, scene=name, target=frame, sources=[frame - 1, frame + 1],
                       loss=float(loss.detach()), gradient_norm=float(norm), elapsed_seconds=perf_counter() - started)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            if step in (1, args.steps) or step % 500 == 0:
                print(json.dumps(row), flush=True)
            if step % 4000 == 0 or step == args.steps:
                updated = {key: param.detach().cpu() for key, param in mutable.items()}
                checkpoint = dict(base, model=base['model'] | updated, step=step, replica_adaptation=record)
                path = args.output / f'step_{step:06d}.pt'
                temporary = path.with_suffix('.tmp')
                torch.save(checkpoint, temporary)
                temporary.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('color', 'gaussian', 'contrast'))
    parser.add_argument('steps', type=int, choices=(24, 12000))
    for name in ('data', 'configs', 'assets', 'base', 'split', 'output'):
        parser.add_argument(name, type=Path)
    train(parser.parse_args())
