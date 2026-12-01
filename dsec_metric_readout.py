"""Event-conditioned metric corrections for frozen two-view EPF geometry."""

import torch
from torch import nn
from torch.nn import functional as F


def metric_features(voxel, depth, depth_confidence, relative_pose, elapsed):
    """Use only event input, elapsed sensor time, and frozen geometry predictions."""
    translation = relative_pose[:, 1, :3, 3]
    magnitude = translation.norm(dim=-1)
    direction = translation / magnitude[:, None].clamp_min(1e-8)
    planes = voxel.float().abs().sum(dim=2).flatten(2)
    activity = (planes > 0).float().mean(dim=-1)
    strength = torch.log1p(planes.mean(dim=-1))
    log_depth = depth.flatten(2).median(dim=-1).values.clamp_min(.01).log()
    confidence = torch.log1p(depth_confidence.flatten(2).median(dim=-1).values.clamp_min(0))
    rotation = relative_pose[:, 1, :3, :3].flatten(1)
    return torch.cat((elapsed.log()[:, None], magnitude.clamp_min(.001).log()[:, None],
                      direction, rotation, activity, strength, log_depth, confidence), dim=-1)


class MetricReadout(nn.Module):
    def __init__(self, mode, input_dim):
        super().__init__()
        self.mode = mode
        self.intercept = nn.Parameter(torch.tensor([0.0 if mode == 'scale' else 1.38629436, 0.0]))
        self.register_buffer('input_mean', torch.zeros(input_dim))
        self.register_buffer('input_std', torch.ones(input_dim))
        if mode == 'conditioned':
            self.residual = nn.Sequential(nn.Linear(input_dim, 32), nn.SiLU(), nn.Linear(32, 3))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features):
        value = self.intercept[[0, 1, 1]].expand(features.shape[0], -1)
        if self.mode == 'conditioned':
            value = value + self.residual(((features-self.input_mean)/self.input_std).clamp(-8, 8))
        elif self.mode == 'scale':
            log_speed = features[:,1]-features[:,0]
            value = value + F.pad(log_speed[:,None],(0,2))
        return value

    def apply_geometry(self, voxel, depth, confidence, relative_pose, elapsed, component='both'):
        features = metric_features(voxel, depth, confidence, relative_pose, elapsed)
        output = self(features.float())
        if component in ('both', 'translation'):
            direction = F.normalize(relative_pose[:, 1, :3, 3], dim=-1, eps=1e-8)
            displacement = elapsed * output[:, 0].clamp(-3, 5).exp()
            relative_pose = relative_pose.clone()
            relative_pose[:, 1, :3, 3] = direction * displacement[:, None]
        if component in ('both', 'depth'):
            depth = depth * output[:, 1:].clamp(-4, 4).exp()[..., None, None]
        return depth, relative_pose


class DirectionReadout(nn.Module):
    """Use the training drive's forward prior and learn when to trust fitted rays."""

    def __init__(self, mode, input_dim):
        super().__init__()
        self.mode = mode
        self.anchor = nn.Parameter(torch.tensor([0.,0.,1.]))
        self.register_buffer('input_mean', torch.zeros(input_dim))
        self.register_buffer('input_std', torch.ones(input_dim))
        if mode == 'adaptive':
            self.gate = nn.Sequential(nn.Linear(input_dim,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features):
        anchor = F.normalize(self.anchor,dim=0).expand(features.shape[0],-1)
        if self.mode == 'anchor':
            return anchor
        normalized = ((features-self.input_mean)/self.input_std).clamp(-8,8)
        weight = self.gate(normalized).sigmoid()
        return F.normalize(anchor.lerp(features[:,2:5],weight),dim=-1,eps=1e-8)

    def apply_geometry(self, voxel, depth, confidence, relative_pose, elapsed, speed=None):
        features = metric_features(voxel,depth,confidence,relative_pose,elapsed)
        unit = self(features.float())
        magnitude = (relative_pose[:,1,:3,3].norm(dim=-1) if speed is None
                     else elapsed*speed(features.float())[:,0].clamp(-3,5).exp())
        updated = relative_pose.clone()
        updated[:,1,:3,3] = magnitude[:,None]*unit
        return depth,updated


def load_metric_readout(checkpoint, device, expected_mode, geometry_sha256):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (state['mode'] != expected_mode or
            state['geometry_weights_sha256'] != geometry_sha256):
        raise ValueError('Metric readout does not match the frozen geometry and evaluation arm')
    predictor = DirectionReadout if expected_mode in ('anchor','adaptive') else MetricReadout
    model = predictor(state['mode'], state['model']['input_mean'].numel())
    model.load_state_dict(state['model'])
    return model.to(device).eval()
