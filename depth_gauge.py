"""Separate event-conditioned depth shape and shared metric-scale corrections."""

import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ('shape', 'scale')


class DepthGauge(nn.Module):
    """Learn either a relative depth field or a single positive scene multiplier."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Unknown depth readout arm: {arm}')
        self.arm = arm
        if arm == 'shape':
            self.readout = nn.Sequential(nn.Conv2d(7, 16, 3, padding=1), nn.SiLU(),
                                         nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                         nn.Conv2d(16, 1, 1))
        else:
            self.readout = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def correction(self, voxel, depth, confidence):
        batch, views, height, width = depth.shape
        with torch.autocast(voxel.device.type, enabled=False):
            guide = F.interpolate(depth.reshape(-1, 1, height, width).float(), (84, 112),
                                  mode='area').clamp_min(.01).log()
            event = F.interpolate(voxel.flatten(0, 1).float().asinh(), (84, 112), mode='area')
            certainty = F.interpolate(confidence.flatten(0, 1)[:, None].float().clamp_min(0).log1p(),
                                      (84, 112), mode='area')
            inputs = torch.cat((event, guide, certainty), dim=1)
            if self.arm == 'scale':
                # One scalar shared across all source depth maps and relative translations.
                context = inputs.mean(dim=(-2, -1)).reshape(batch, views, 7).mean(dim=1)
                return (math.log(16) * self.readout(context).tanh()).reshape(batch, 1, 1, 1)
            offset = self.readout(inputs).tanh()
            offset = F.interpolate(offset, (height, width), mode='bilinear', align_corners=False)
            offset = offset.reshape(batch, views, height, width)
            return offset - offset.mean(dim=(-2, -1), keepdim=True)

    def forward(self, voxel, depth, confidence, relative):
        gain = self.correction(voxel, depth, confidence).exp()
        if self.arm == 'scale':
            top = torch.cat((relative[..., :3, :3], relative[..., :3, 3:] * gain), dim=-1)
            relative = torch.cat((top, relative[..., 3:, :]), dim=-2)
        return depth * gain, relative

    def loss(self, voxel, depth, confidence, reference, depth_cap):
        delta = self.correction(voxel, depth, confidence)
        valid = torch.isfinite(reference) & (reference >= .1) & (reference <= depth_cap)
        valid &= torch.isfinite(depth) & (depth > 0)
        pixels = int(valid.sum())
        if pixels == 0:
            return delta.sum() * 0, pixels
        log_error = (reference.clamp_min(.01).log() - depth.clamp_min(.01).log()).masked_fill(~valid, 0)
        if self.arm == 'scale':
            target = log_error.sum(dim=(-3, -2, -1)) / valid.sum(dim=(-3, -2, -1)).clamp_min(1)
            supported = valid.flatten(1).any(dim=1)
            return F.smooth_l1_loss(delta.flatten()[supported], target[supported], beta=.1), pixels
        error = (delta - log_error).masked_fill(~valid, 0)
        mean = error.sum(dim=(-2, -1), keepdim=True) / valid.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
        centered = (error - mean)[valid]
        return F.smooth_l1_loss(centered, torch.zeros_like(centered), beta=.1), pixels
