"""Reallocate octree leaves without discarding occupied cells or changing the splat budget."""

import math

import torch
from torch.nn import functional as F


ALLOCATION_MODES = ('activity', 'entropy')
EXCHANGE_FRACTION = .125


@torch.no_grad()
def event_detail(voxel, depth, mode):
    """Use event support and local depth agreement, with optional temporal entropy."""
    if mode not in ALLOCATION_MODES:
        raise ValueError(f'Unknown octree allocation mode: {mode}')
    b, v, bins, h, w = voxel.shape
    activity = voxel.reshape(b * v, bins, h, w).float().abs()
    mass = activity.sum(1, keepdim=True)
    local = F.avg_pool2d(mass, 5, stride=1, padding=2, count_include_pad=False)
    signal = mass / (1 + local + mass)
    if mode == 'entropy':
        probability = activity / mass.clamp_min(1e-6)
        entropy = -(probability * probability.clamp_min(1e-6).log()).sum(1, keepdim=True) / math.log(bins)
        signal = signal * entropy
    depth = depth.reshape(b * v, 1, h, w).float()
    finite = torch.isfinite(depth) & (depth > 0)
    safe = depth.masked_fill(~finite, 0)
    observed = F.avg_pool2d(safe, 3, stride=1, padding=1)
    support = F.avg_pool2d(finite.float(), 3, stride=1, padding=1)
    observed = observed / support.clamp_min(1e-6)
    agreement = 1 / (1 + (safe - observed).abs() / (.05 + .03 * safe))
    return (signal * agreement * finite).reshape(b, -1)


@torch.no_grad()
def cell_scores(memberships, counts, views, confidence, detail):
    source_views = int(views.max()) + 1
    reliability = confidence / (confidence + 1)
    scores = []
    for owners, support in zip(memberships, counts, strict=True):
        pairs = torch.unique(owners * source_views + views)
        views_per_cell = torch.bincount(pairs // source_views, minlength=len(support))
        coverage = .5 + .5 * views_per_cell.float() / source_views
        mass = detail.new_zeros(len(support)).index_add_(0, owners, detail * reliability)
        scores.append(coverage * mass / support)
    return scores


@torch.no_grad()
def exchange_leaves(coords, selected, priorities):
    """Exchange split decisions among branches with equal occupied child counts."""
    from vggt.heads.multiscale_spunet_encoder import lookup_rows

    masks = []
    for grid, leaves in zip(coords, selected, strict=True):
        active = torch.zeros(len(grid), dtype=torch.bool, device=grid.device)
        active[leaves] = True
        masks.append(active)
    moved = []
    ancestry = []
    for level, priority in enumerate(priorities[:-1]):
        parents = lookup_rows(coords[level], coords[level + 1] // 2)
        ancestry.append(parents)
        coarse, child = masks[level:level + 2]
        total = torch.bincount(parents, minlength=len(coarse))
        active_children = total.new_zeros(len(coarse)).index_add_(0, parents, child.long())
        merge = (~coarse) & (active_children == total)
        promote = torch.zeros_like(coarse)
        demote = torch.zeros_like(coarse)
        for count in range(2, 9):
            splittable = (coarse & (total == count) & (priority > 0)).nonzero().flatten()
            mergeable = (merge & (total == count)).nonzero().flatten()
            budget = min(len(splittable), math.ceil(len(mergeable) * EXCHANGE_FRACTION))
            gain = splittable[priority[splittable].argsort(descending=True, stable=True)[:budget]]
            cost = mergeable[priority[mergeable].argsort(stable=True)[:budget]]
            better = priority[gain] > priority[cost] + 1e-6
            promote[gain[better]] = True
            demote[cost[better]] = True
        coarse[promote] = False
        coarse[demote] = True
        child[promote[parents]] = True
        child[demote[parents]] = False
        moved.append(int(promote.sum()))
    leaves = [mask.nonzero().flatten() for mask in masks]
    if any(len(before) != len(after) for before, after in zip(selected, leaves, strict=True)):
        raise ValueError('Octree allocation must preserve the Gaussian budget at every level')
    coverage = masks[0].long()
    for level, parents in enumerate(ancestry):
        coverage = coverage[parents] + masks[level + 1]
    if not coverage.eq(1).all():
        raise ValueError('Every occupied finest cell must have exactly one covering Gaussian leaf')
    return leaves, moved
