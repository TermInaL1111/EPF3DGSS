"""Recover event-supported depth discontinuities before lifting points to 3D."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ('geometry', 'accumulated', 'fixed_edge', 'temporal')
METRIC_ARMS = ('geometry', 'temporal', 'temporal_metric')


def boundary_evidence(inputs, arm):
    return inputs['temporal'] if arm=='temporal_metric' else inputs[arm]


def fixed_edge(counts):
    # E2EGS Eqs. 1–2 with overlapping stride-one patches and a continuous confidence map.
    signed = counts[:, 1] - counts[:, 0]
    kernel = torch.exp(-.5 * torch.arange(-2, 3, device=counts.device).float().square())
    kernel = kernel / kernel.sum()
    blurred = F.conv2d(signed.flatten(0, 1)[:, None], (kernel[:, None] * kernel)[None, None],
                       padding=2).reshape_as(signed)
    delta = blurred.diff(dim=1).abs()
    average = F.avg_pool2d(delta, 5, stride=1, padding=2, count_include_pad=False)
    second = F.avg_pool2d(delta.square(), 5, stride=1, padding=2, count_include_pad=False)
    variance = (second - average.square()).clamp_min(0).amax(dim=1, keepdim=True)
    confidence = F.max_pool2d(variance, 5, stride=1, padding=2)
    return confidence / confidence.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def evidence(counts):
    accumulated = counts.sum(dim=2, keepdim=True).expand_as(counts)
    return dict(geometry=torch.zeros_like(counts).flatten(1, 2),
                accumulated=accumulated.flatten(1, 2).log1p(),
                fixed_edge=fixed_edge(counts).expand(-1, 10, -1, -1),
                temporal=counts.flatten(1, 2).log1p())


def event_bins(packet, shape, bins=5):
    """Keep event polarities separate and bin the raw timestamps within the packet."""
    height, width = shape
    x, y, t, p = packet
    mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, t, p = x[mask], y[mask], t[mask], p[mask]
    counts = np.zeros((2, bins, height, width), dtype=np.float32)
    if t.size:
        time = ((t - t.min()) / max(float(t.max() - t.min()), 1e-12) * bins).astype(int)
        np.add.at(counts, ((p > 0).astype(int), time.clip(max=bins-1), y.astype(int), x.astype(int)), 1)
    return torch.from_numpy(counts)


class EventDepthBoundary(nn.Module):
    """Predict local sample offsets, a log-depth residual and two directed edge logits."""

    def __init__(self, token_width=768):
        super().__init__()
        self.project = nn.Conv2d(token_width, 16, 1)
        self.refine = nn.Sequential(nn.Conv2d(28, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 5, 3, padding=1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, tokens, depth, confidence, evidence):
        height, width = evidence.shape[-2:]
        size = (height, width)
        coarse = depth.clamp_min(1e-6).log()
        dense = F.interpolate(coarse, size, mode='bilinear', align_corners=False)
        conf = F.interpolate(confidence.clamp_min(0).log1p(), size, mode='bilinear', align_corners=False)
        features = F.interpolate(self.project(tokens), size, mode='bilinear', align_corners=False)
        offsets, residual, edges = self.refine(torch.cat((features, dense, conf, evidence), dim=1)).split((2, 1, 2), 1)
        x = (torch.arange(width, device=depth.device, dtype=depth.dtype) + .5) * (2 / width) - 1
        y = (torch.arange(height, device=depth.device, dtype=depth.dtype) + .5) * (2 / height) - 1
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        grid = torch.stack((grid_x, grid_y), dim=-1)[None]
        # Bound the displacements to one coarse-pixel step along each axis.
        step = depth.new_tensor([2 / depth.shape[-1], 2 / depth.shape[-2]])
        grid = grid + offsets.float().tanh().permute(0, 2, 3, 1) * step
        sampled = F.grid_sample(coarse, grid, padding_mode='border', align_corners=False)
        return sampled + residual.float(), edges.float()



def load_temporal_boundary(state, device):
    head = EventDepthBoundary().to(device).eval().requires_grad_(False)
    head.load_state_dict(state)
    return head


def restore_depth_scale(log_depth, coarse_depth):
    """Preserve the DVLT depth gauge when applying scale-invariant offsets."""
    reference = F.interpolate(coarse_depth.float().clamp_min(1e-6).log(),
                              log_depth.shape[-2:],mode='bilinear',align_corners=False)
    offset = (log_depth-reference).flatten(1).median(dim=1).values
    return (log_depth-offset[:,None,None,None]).exp(), offset


def temporal_corrector(head, counts, empty=False, preserve_scale=False):
    features = (torch.zeros_like(counts) if empty else counts).flatten(1, 2).log1p()

    def refine(tokens, depth, confidence):
        log_depth, edges = head(tokens.float(), depth, confidence, features)
        depth = restore_depth_scale(log_depth,depth)[0] if preserve_scale else log_depth.exp()
        return depth, edges

    return refine


def metric_boundary_refinements(heads, counts, metric_scale):
    """Hold the original renderer gauge for shape controls and evaluate metres separately."""
    inputs = evidence(counts)

    def make_refiner(arm, use_metres):
        head = heads[arm]
        features = boundary_evidence(inputs,arm)

        def refine(tokens, depth, confidence):
            log_depth, _ = head(tokens.float(),depth,confidence,features)
            if use_metres:
                return log_depth.exp()/metric_scale
            return restore_depth_scale(log_depth,depth)[0]

        return refine

    branches = {f'boundary_{arm}':make_refiner(arm,False) for arm in METRIC_ARMS}
    branches['boundary_temporal_metric_meters'] = make_refiner('temporal_metric', True)
    return branches


def pixel_boundary_probability(edges):
    """Convert right/down adjacency predictions to incident scores per pixel."""
    horizontal = edges[:, :1, :, :-1].sigmoid()
    vertical = edges[:, 1:, :-1, :].sigmoid()
    return torch.maximum(
        torch.maximum(F.pad(horizontal, (0, 1)), F.pad(horizontal, (1, 0))),
        torch.maximum(F.pad(vertical, (0, 0, 0, 1)), F.pad(vertical, (0, 0, 1, 0))),
    )

def adjacent(values):
    return (values[..., :, 1:] - values[..., :, :-1],
            values[..., 1:, :] - values[..., :-1, :])


def depth_loss(prediction, edges, reference, *, metric_weight=0., tile_weight=0.,
               exact_scale_gradient=False):
    target = reference.clamp_min(1e-6).log()
    valid = torch.isfinite(reference) & (reference >= .1) & (reference <= 200)
    reference = torch.where(valid, target, 0)
    error = prediction - reference
    scale_error = error[valid].mean()
    # Differentiating the center removes the shape term's gradient along a uniform log-depth shift.
    center = scale_error if exact_scale_gradient else scale_error.detach()
    centered = error - center
    depth = centered[valid].abs().mean()
    pair_masks = (valid[..., :, 1:] & valid[..., :, :-1],
                  valid[..., 1:, :] & valid[..., :-1, :])
    classification, discontinuity = [], []
    for pred, true, mask, logits in zip(adjacent(prediction), adjacent(reference), pair_masks,
                                      (edges[:, :1, :, :-1], edges[:, 1:, :-1, :]), strict=True):
        difference = true.abs()
        positive = mask & (difference >= math.log1p(.10))
        negative = mask & (difference <= math.log1p(.02))
        if positive.any():
            discontinuity.append(F.smooth_l1_loss(pred[positive], true[positive], beta=.1))
            classification.append(F.softplus(-logits[positive]).mean())
        if negative.any():
            classification.append(F.softplus(logits[negative]).mean())
    result = depth + .5 * sum(discontinuity) / max(1, len(discontinuity)) + .1 * sum(classification) / max(1, len(classification))
    if metric_weight:
        result = result + metric_weight*F.smooth_l1_loss(scale_error,torch.zeros_like(scale_error),beta=.25)
    if tile_weight:
        tile_shape = (max(1,error.shape[-2]//32),max(1,error.shape[-1]//32))
        coverage = F.adaptive_avg_pool2d(valid.float(),tile_shape)
        means = F.adaptive_avg_pool2d(torch.where(valid,error-scale_error,0.),tile_shape)
        supported = coverage>=.25
        if supported.any():
            offsets = means[supported]/coverage[supported]
            result = result + tile_weight*F.smooth_l1_loss(offsets,torch.zeros_like(offsets),beta=.15)
    return result
