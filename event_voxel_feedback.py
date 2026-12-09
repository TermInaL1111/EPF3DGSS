"""Coarse event-supported 3D context for the frozen DVLT decoders."""

import torch
from torch import nn
import torch.nn.functional as F


def spatial_geometry(depth, intrinsics, c2w, event_voxel, grid_size):
    views, h, w = depth.shape
    ph, pw = grid_size
    z = F.interpolate(depth[:, None], size=grid_size, mode='area')[:, 0].flatten(1)
    y, x = torch.meshgrid(torch.arange(ph, device=z.device), torch.arange(pw, device=z.device), indexing='ij')
    pixels = torch.stack(((x + .5) * w / pw - .5, (y + .5) * h / ph - .5, torch.ones_like(x)), -1)
    local = (pixels.reshape(-1, 3) @ torch.linalg.inv(intrinsics).transpose(1, 2)) * z[..., None]
    points = local @ c2w[:, :3, :3].transpose(1, 2) + c2w[:, None, :3, 3]
    activity = F.adaptive_avg_pool2d(event_voxel.abs().sum(1, keepdim=True), grid_size).flatten(1)
    valid = torch.isfinite(points).all(-1) & torch.isfinite(z) & (z > .001) & (activity > 0)
    width = z[torch.isfinite(z) & (z > .001)].median() if (z > .001).any() else z.new_tensor(1.)
    return points, valid, width.clamp_min(.001) * .06


def reprojection_support(points, depth, intrinsics, c2w):
    views, h, w = depth.shape
    flat = points.flatten(0, 1)
    local = (flat[None] - c2w[:, None, :3, 3]) @ c2w[:, :3, :3]
    projected = local @ intrinsics.transpose(1, 2)
    pixels = projected[..., :2] / local[..., 2:3].clamp_min(1e-6)
    uv = (pixels + .5) * pixels.new_tensor([2 / w, 2 / h]) - 1
    observed = F.grid_sample(depth[:, None], uv[:, None], mode='nearest', align_corners=False)[:, 0, 0]
    close = (observed - local[..., 2]).abs() <= .05 * local[..., 2].clamp_min(.001)
    visible = (uv.abs() < 1).all(-1) & (local[..., 2] > .001) & close
    return visible.reshape(views, views, -1)


class CoarseVoxelFeedback(nn.Module):
    """Pool occupied voxels, interpolate neighbors and inject a zero-start token residual."""

    def __init__(self, cross_view):
        super().__init__()
        self.cross_view = cross_view
        self.encode = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU())
        self.enhance = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU())
        self.output = nn.Linear(64, 768)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def scene(self, features, depth, k, pose, voxel, size):
        views, patch_count, _ = features.shape
        with torch.no_grad(), torch.autocast(depth.device.type, enabled=False):
            points, valid, width = spatial_geometry(depth, k, pose, voxel, size)
            if self.cross_view:
                support = reprojection_support(points, depth, k, pose)
                view_ids = torch.arange(views, device=depth.device)
                support[view_ids, view_ids] = False
                valid &= support.any(dim=0)
            ids = torch.arange(views, device=depth.device)[:, None].expand_as(valid)[valid]
            xyz = points[valid]
            cell = (xyz / width).floor().long()
            if not self.cross_view:
                cell = torch.cat((ids[:, None], cell), dim=1)
            occupied, membership, counts = torch.unique(cell, dim=0, return_inverse=True, return_counts=True)
            if not occupied.numel():
                return features.new_zeros((views, patch_count, 768)), valid.float().mean()
            order = membership.argsort(stable=True)
            centers = torch.segment_reduce(xyz[order], 'mean', lengths=counts)
            distance = torch.cdist(xyz / width, centers / width)
            if not self.cross_view:
                distance.masked_fill_(ids[:, None] != occupied[:, 0], torch.inf)
            radius, neighbors = distance.topk(min(4, len(occupied)), largest=False)
            score = torch.where(radius <= 2, (radius + .25).reciprocal(), 0.)
            score /= score.sum(-1, keepdim=True).clamp_min(1e-6)
        pooled = torch.segment_reduce(features[valid][order].float(), 'mean', lengths=counts).to(features.dtype)
        context = self.enhance(pooled)
        interpolated = (context[neighbors] * score[..., None].to(context.dtype)).sum(1)
        residual = self.output(interpolated)
        index = valid.flatten().nonzero(as_tuple=True)[0]
        return residual.new_zeros(views * patch_count, 768).index_copy(0, index, residual).reshape(
            views, patch_count, 768), valid.float().mean()

    def forward(self, patch_tokens, depth, intrinsics, c2w, voxel, size):
        batch, views = depth.shape[:2]
        features = self.encode(patch_tokens).reshape(batch, views, -1, 64)
        results = [self.scene(x, z, k, pose, events, size)
                   for x, z, k, pose, events in zip(features, depth, intrinsics, c2w, voxel, strict=True)]
        residual, coverage = map(torch.stack, zip(*results, strict=True))
        return residual.reshape_as(patch_tokens), coverage


def feedback_geometry_losses(raw, anchor, scale, depth, k, reference_c2w):
    from dvlt.common.rays import compute_world_rays

    predicted = raw['depth'][..., 0].float()
    b, s, h, w = predicted.shape
    metric = F.interpolate((scale * predicted).flatten(0, 1)[:, None], size=depth.shape[-2:],
                           mode='bilinear', align_corners=False).reshape_as(depth)
    valid = (depth >= .1) & torch.isfinite(depth)
    depth_loss = F.smooth_l1_loss(metric[valid].clamp_min(.001).log(), depth[valid].log(), beta=.1, reduction='sum')
    depth_loss = depth_loss / valid.sum().clamp_min(1)
    with torch.no_grad():
        pose = reference_c2w.float().clone()
        pose[..., :3, 3] /= scale
        pose = anchor @ pose
        calibration = k.float().clone()
        calibration[..., :2, 2] += .5
        target = compute_world_rays(pose, calibration, h, w)[:, :, 7::14, 7::14]
    rays = raw['rays'][:, :, 7::14, 7::14].float()
    angle_loss = (F.normalize(rays[..., :3], dim=-1) - F.normalize(target[..., :3], dim=-1)).square().mean()
    origin_loss = F.smooth_l1_loss(rays[..., 3:] * scale, target[..., 3:] * scale, beta=.1)
    return dict(feedback_depth_loss=depth_loss, feedback_ray_loss=angle_loss, feedback_origin_loss=origin_loss)
