"""A Gaussian readout that decodes occupied 3D voxels."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

FREQUENCY_HEAD = 'octree_pixel_visibility_fpa'
FREQUENCY_RESIDUAL_HEAD = 'octree_pixel_visibility_frequency_residual'
LEAF_POSITION_HEAD = 'octree_pixel_visibility_leaf_position'
VISIBILITY_HEADS = ('octree_pixel_visibility_only', 'octree_pixel_visibility',
                    FREQUENCY_HEAD, FREQUENCY_RESIDUAL_HEAD, LEAF_POSITION_HEAD)


def haar_high_bands(events):
    events = events.float()
    a, b = events[..., ::2, ::2], events[..., ::2, 1::2]
    c, d = events[..., 1::2, ::2], events[..., 1::2, 1::2]
    return .5 * torch.cat((a + b - c - d, a - b + c - d, a - b - c + d), dim=1)


class EventFrequencyGate(nn.Module):
    """Modulate the shallow color residual using directional Haar bands."""

    def __init__(self):
        super().__init__()
        self.shallow = nn.Conv2d(5, 8, 3, padding=1, bias=False)
        self.modulation = nn.Conv2d(24, 1, 1, bias=False)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, event_bins, shallow):
        bands = haar_high_bands(self.shallow(event_bins))
        mask = F.interpolate(self.modulation(bands).sigmoid() - .5, size=shallow.shape[-2:],
                             mode='bilinear', align_corners=False)
        return shallow * (self.gain.to(shallow.dtype) * mask)


class EventFrequencyResidual(nn.Module):
    """Decode signed high frequencies directly onto the color-logit raster."""

    def __init__(self):
        super().__init__()
        self.shallow = nn.Conv2d(5, 8, 3, padding=1, bias=False)
        self.to_pixels = nn.Conv2d(24, 4, 1, bias=False)
        nn.init.zeros_(self.to_pixels.weight)

    def forward(self, event_bins):
        bands = haar_high_bands(self.shallow(event_bins))
        values = self.to_pixels(bands).float()
        return F.pixel_shuffle(values - values.mean(dim=1, keepdim=True), 2)


class VoxelGaussianHead(nn.Module):
    """Reassemble recurrent features, fuse them spatially, then fuse in 3D."""

    voxel_size_m = .05

    def __init__(self, octree=False, per_pixel_color=False, center_color=False, voxel_size=None,
                 color_width=None, color_layers=1, color_frequency=False, color_residual=False,
                 leaf_position=False):
        super().__init__()
        self.octree = octree
        self.per_pixel_color = per_pixel_color
        self.center_color = center_color
        if voxel_size is not None:
            self.voxel_size_m = float(voxel_size)
        width = 24
        self.projections = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.refine = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                          nn.Conv2d(width, width, 3, padding=1))
            for _ in range(4))
        self.appearance = nn.Conv2d(17, width, 3, padding=1)
        self.color_frequency = EventFrequencyGate() if color_frequency else None
        self.color_residual = EventFrequencyResidual() if color_residual else None
        self.leaf_position = nn.Linear(width, 1, bias=False) if leaf_position else None
        if self.leaf_position is not None:
            nn.init.zeros_(self.leaf_position.weight)
        self.attributes = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Linear(48, 9))
        nn.init.zeros_(self.attributes[-1].weight)
        nn.init.zeros_(self.attributes[-1].bias)
        if per_pixel_color:
            hidden = color_width or width
            layers = [nn.Conv2d(width, hidden, 3, padding=1), nn.GELU()]
            for _ in range(color_layers - 1):
                layers += [nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU()]
            layers.append(nn.Conv2d(hidden, 1, 1))
            self.color_head = nn.Sequential(*layers)
            nn.init.zeros_(self.color_head[-1].weight)
            nn.init.zeros_(self.color_head[-1].bias)

    @staticmethod
    def visibility_color(centers, width, fallback, inputs):
        colors, intrinsic, pose, depth, event_support = inputs
        with torch.autocast(centers.device.type, enabled=False):
            local = (centers[None] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
            projected = local @ intrinsic.transpose(-1, -2)
            z = local[..., 2]
            pixel = projected[..., :2] / z.clamp_min(1e-6)[..., None]
            # Intrinsics are on the DVLT grid; the maps cover the same extent
            # after half-pixel resizing. Nearest depth avoids interpolating
            # foreground and background into a surface that does not exist.
            grid = (pixel + .5) * pixel.new_tensor([2 / 224, 2 / 168]) - 1
            color = F.grid_sample(colors[:, None], grid[:, None], padding_mode='border',
                                  align_corners=False)[:, 0, 0]
            observed_z = F.grid_sample(depth[:, None], grid[:, None], mode='nearest',
                                       align_corners=False)[:, 0, 0]
            in_view = (z > 0) & (grid.abs() < 1).all(-1)
            residual = (observed_z - z).abs()
            # A leaf center can be displaced from an individual surface sample.
            tolerance = 2 * width + .01 * z.clamp_min(0)
            visibility = torch.where(in_view & (observed_z > 0) & torch.isfinite(observed_z),
                                     (1 - residual / tolerance).clamp_min(0), 0.)
            weight = visibility
            if event_support is not None:
                support = F.grid_sample(event_support[:, None], grid[:, None],
                                        padding_mode='border', align_corners=False)[:, 0, 0]
                weight = weight * (1 + support.clamp(0, 10).log1p())
            visible = (weight * color).sum(0) / weight.sum(0).clamp_min(1e-8)
            blend = .5 * visibility.sum(0).clamp(max=1)
            return fallback.lerp(visible, blend)

    def forward(self, pyramid, appearance, points, valid, confidence=None, boundary=None,
                event_leaf_ranking=False, matched_leaf_budget=False, source_intrinsics=None,
                view_geometry=None):
        fused = None
        for patch, project, refine, size in zip(
                reversed(pyramid), self.projections, self.refine,
                ((6, 8), (12, 16), (24, 32), (48, 64)), strict=True):
            level = F.interpolate(project(patch), size, mode='bilinear', align_corners=False)
            if fused is not None:
                level = level + F.interpolate(fused, size, mode='bilinear', align_corners=False)
            fused = level + refine(level)
        shallow = self.appearance(appearance)
        fused = shallow + F.interpolate(fused, appearance.shape[-2:], mode='bilinear', align_corners=False)
        dense = F.gelu(fused)
        color_map, color0, source_k = None, None, None
        if self.per_pixel_color:
            color_input = dense
            if self.color_frequency is not None:
                # EventDVLT appends five signed event bins to the appearance channels.
                color_input = F.gelu(fused + self.color_frequency(appearance[:, -5:], shallow))
            color_logits = self.color_head(color_input)
            color = torch.sigmoid(color_logits).float()
            if self.color_residual is not None:
                logits = color_logits.float()
                correction = torch.sigmoid(logits + self.color_residual(appearance[:, -5:])) - logits.sigmoid()
                color = (color + correction).clamp(0, 1)
            color_map = color.reshape(points.shape[0], -1)
            if self.center_color and source_intrinsics is not None:
                views = appearance.shape[0] // points.shape[0]
                color0 = color_map.view(points.shape[0], views, appearance.shape[-2],
                                        appearance.shape[-1])[:, 0]
                base = source_intrinsics.view(points.shape[0], views, 3, 3)[:, 0].float()
                sx, sy = 640 / 224, 480 / 168
                source_k = base.clone()
                source_k[:, 0, 0] *= sx
                source_k[:, 0, 2] = (base[:, 0, 2] + .5) * sx - .5
                source_k[:, 1, 1] *= sy
                source_k[:, 1, 2] = (base[:, 1, 2] + .5) * sy - .5
        dense = dense.permute(0, 2, 3, 1).reshape(points.shape[0], -1, dense.shape[1])
        if self.octree:
            views = torch.arange(appearance.shape[0] // points.shape[0], device=points.device)
            views = views.repeat_interleave(appearance.shape[-2] * appearance.shape[-1])
            boundaries = [None] * len(points) if boundary is None else boundary
            visibility = [None] * len(points)
            if view_geometry is not None:
                layout = (len(points), -1, *appearance.shape[-2:])
                intrinsic, pose, depth, event_support = view_geometry
                support = [None] * len(points) if event_support is None else event_support
                visibility = list(zip(color_map.reshape(layout), intrinsic, pose, depth, support, strict=True))
            scenes = [
                self.decode_octree(xyz[mask], features[mask], views[mask], conf[mask],
                                   None if score is None else score[mask],
                                   event_leaf_ranking, matched_leaf_budget,
                                   None if color_map is None else color_map[index][mask],
                                   None if color0 is None else color0[index],
                                   None if source_k is None else source_k[index], visibility[index])
                for index, (xyz, features, mask, conf, score) in enumerate(zip(
                    points, dense, valid, confidence, boundaries, strict=True))
            ]
        else:
            scenes = [self.decode_scene(xyz[mask], features[mask])
                      for xyz, features, mask in zip(points, dense, valid, strict=True)]
        cloud = {key: pad_sequence([scene[key] for scene in scenes], batch_first=True)
                 for key in scenes[0]}
        counts = torch.tensor([len(scene['opacity']) for scene in scenes], device=points.device)
        padding = torch.arange(cloud['opacity'].shape[1], device=points.device)[None] >= counts[:, None]
        identity = cloud['quats'].new_tensor([1., 0., 0., 0.])
        cloud['quats'] = torch.where(padding[..., None], identity, cloud['quats'])
        cloud['scales'] = cloud['scales'].masked_fill(padding[..., None], self.voxel_size_m / 2)
        cloud['gaussian_count'] = counts
        return cloud

    def decode_scene(self, points, features):
        if not len(points):
            raise ValueError('No valid candidates in the DVLT pointmap')
        points, features = points.float(), features.float()
        cells = (points / self.voxel_size_m).floor().long()
        _, membership, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
        centers = points.new_zeros(len(counts), 3).index_add_(0, membership, points) / counts[:, None]
        fused = features.new_zeros(len(counts), features.shape[-1]).index_add_(
            0, membership, features) / counts[:, None]
        return self.decode_attributes(centers, fused, self.voxel_size_m)

    def decode_octree(self, points, features, views, confidence, boundary=None,
                      event_leaf_ranking=True, matched_leaf_budget=False, colors=None,
                      color0=None, source_k=None, view_appearance=None):
        from vggt.utils.octdensify import max_view_counts, select_leaves

        if not len(points):
            raise ValueError('No valid candidates in the DVLT pointmap')
        points, features = points.float(), features.float()
        confidence = confidence.float().nan_to_num(posinf=0, neginf=0).clamp_min(0)
        member_weight = None
        if self.leaf_position is not None:
            with torch.autocast(features.device.type, enabled=False):
                position_weight = self.leaf_position(features).squeeze(-1).clamp(-4, 4).exp()
                member_weight = confidence * position_weight
        fine = ((points - points.amin(0)) / self.voxel_size_m).floor().long()
        coords, memberships, counts, view_counts = [], [], [], []
        for factor in (4, 2, 1):
            grid, ids, support = torch.unique(fine // factor, dim=0, return_inverse=True, return_counts=True)
            coords.append(grid)
            memberships.append(ids)
            counts.append(support)
            view_counts.append(max_view_counts(ids, views, len(grid)))
        geometric_leaves = select_leaves(coords, view_counts, ('point_count',) * 2, (.3, .3), None)
        leaves, budget = geometric_leaves, None
        if boundary is not None:
            priorities = []
            for ids, support, views_by_cell in zip(memberships, counts, view_counts, strict=True):
                mass = points.new_zeros(len(support)).index_add_(0, ids, confidence)
                edge_mass = points.new_zeros(len(support)).index_add_(0, ids, boundary.float() * confidence)
                geometric = views_by_cell.float().log1p()
                priorities.append(geometric / geometric.amax().clamp_min(1e-8)
                                  + edge_mass / mass.clamp_min(1e-8))

            def score(selected, level):
                return priorities[level][selected[level]]

            event_leaves = select_leaves(coords, view_counts, ('learned_score',) * 2, (.3, .3), score)
            if event_leaf_ranking:
                leaves = event_leaves
            if matched_leaf_budget:
                budget = min(sum(len(ids) for ids in selection) for selection in (geometric_leaves, event_leaves))
        centers, fused, widths, base_colors = [], [], [], []
        for factor, ids, support, selected in zip((4, 2, 1), memberships, counts, leaves, strict=True):
            count = len(support)
            sums = points.new_zeros(count).index_add_(0, ids, confidence)
            weighted = points.new_zeros(count, 3).index_add_(0, ids, points * confidence[:, None])
            mean = points.new_zeros(count, 3).index_add_(0, ids, points) / support[:, None]
            center = torch.where(sums[:, None] > 0, weighted / sums[:, None].clamp_min(1e-12), mean)
            features_by_cell = features.new_zeros(count, features.shape[-1]).index_add_(
                0, ids, features) / support[:, None]
            rendered_center = center
            if member_weight is not None:
                # Heatmap expectation over fixed leaf members in world coordinates.
                # Preserve the original mean when all confidences in a leaf vanish.
                adjusted_mass = points.new_zeros(count).index_add_(0, ids, member_weight)
                adjusted_sum = points.new_zeros(count, 3).index_add_(0, ids, points * member_weight[:, None])
                rendered_center = torch.where(sums[:, None] > 0,
                                              adjusted_sum / adjusted_mass[:, None].clamp_min(1e-12),
                                              center)
            centers.append(rendered_center[selected])
            fused.append(features_by_cell[selected])
            widths.append(points.new_full((len(selected), 1), self.voxel_size_m * factor))
            if colors is not None:
                color_by_cell = colors.new_zeros(count).index_add_(0, ids, colors) / support
                base = color_by_cell[selected]
                if color0 is not None and source_k is not None:
                    uvz = center[selected] @ source_k.transpose(0, 1)
                    z = uvz[:, 2]
                    u = uvz[:, 0] / z.clamp_min(1e-6)
                    v = uvz[:, 1] / z.clamp_min(1e-6)
                    valid = (z > 0) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
                    grid = torch.stack(((u + .5) / 640 * 2 - 1, (v + .5) / 480 * 2 - 1), -1)
                    sampled = F.grid_sample(color0[None, None], grid[None, None],
                                            align_corners=False)[0, 0, 0]
                    base = torch.where(valid, sampled, base)
                if view_appearance is not None:
                    base = self.visibility_color(center[selected], self.voxel_size_m * factor, base, view_appearance)
                base_colors.append(base)
        cloud = self.decode_attributes(torch.cat(centers), torch.cat(fused), torch.cat(widths),
                                       None if colors is None else torch.cat(base_colors))
        if budget is not None and budget < len(cloud['opacity']):
            keep = torch.argsort(cloud['opacity'].detach(), descending=True, stable=True)[:budget].sort().values
            cloud = {key: value[keep] for key, value in cloud.items()}
        return cloud

    def decode_attributes(self, centers, fused, voxel_size, base_color=None):
        sizes, rotation, gray, opacity = self.attributes(fused).float().split((3, 4, 1, 1), dim=-1)
        quaternion = F.normalize(rotation + rotation.new_tensor([1., 0., 0., 0.]), dim=-1)
        if base_color is not None:
            gray = (base_color[:, None] + .25 * torch.tanh(gray)).clamp(0, 1)
        else:
            gray = gray.sigmoid()
        return dict(centers=centers, scales=sizes.clamp(-3, 3).exp() * (voxel_size / 2),
                    quats=quaternion, gray=gray, opacity=(opacity[:, 0] - 1).sigmoid())
