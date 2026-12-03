"""A query-independent grayscale correction inferred from the event-built scene."""

import math

import torch
from torch import nn


class GaussianExposure(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, gray, voxel, counts):
        with torch.autocast(voxel.device.type, enabled=False):
            events = voxel.float().asinh()
            channels = (1, 3, 4)
            gray = gray.float()
            valid = torch.arange(gray.shape[1], device=gray.device)[None, :, None] < counts[:, None, None]
            mean = (gray * valid).sum(dim=1) / counts[:, None]
            spread = (((gray - mean[:, None]).square() * valid).sum(dim=1) / counts[:, None]).sqrt()
            support = (events != 0).any(dim=2).float().mean(dim=(1, 2, 3), keepdim=False)[:, None]
            stats = torch.cat((events.mean(channels), events.abs().mean(channels), support, mean, spread), dim=1)
            contrast, offset = self.readout(stats).tanh().unbind(dim=1)
            gain = (math.log(2) * contrast).expm1()
            adjusted = (gray + gain[:, None, None] * (gray - .5) + .25 * offset[:, None, None]).clamp(0., 1.)
            return torch.where(valid, adjusted, gray)
