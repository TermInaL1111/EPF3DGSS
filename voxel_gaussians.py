"""A Gaussian readout that decodes occupied 3D voxels."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

FREQUENCY_HEAD = 'octree_pixel_visibility_fpa'
FREQUENCY_RESIDUAL_HEAD = 'octree_pixel_visibility_frequency_residual'
LEAF_POSITION_HEAD = 'octree_pixel_visibility_leaf_position'
SUBPIXEL_HEAD = 'octree_pixel_visibility_subpixel'
SURFACE_SUBPIXEL_HEAD = 'octree_pixel_visibility_surface_subpixel'
MULTISCALE_FREQUENCY_HEAD = 'octree_pixel_visibility_multiscale_frequency'
SUBPIXEL_FREQUENCY_HEAD = 'octree_pixel_visibility_subpixel_frequency'
FEATURE_READOUT_HEAD = 'octree_pixel_visibility_feature_readout'
SOURCE_RASTER_HEAD = 'octree_pixel_visibility_source_raster'
PIXEL_ATTRIBUTES_HEAD = 'octree_pixel_visibility_pixel_attributes'
SPARSE_CONTEXT_HEAD = 'octree_pixel_visibility_sparse_context'
EVENT_APPEARANCE_HEAD = 'octree_pixel_visibility_event_appearance'
VISIBILITY_HEADS = ('octree_pixel_visibility_only', 'octree_pixel_visibility',
                    FREQUENCY_HEAD, FREQUENCY_RESIDUAL_HEAD, LEAF_POSITION_HEAD,
                    SUBPIXEL_HEAD, SURFACE_SUBPIXEL_HEAD, MULTISCALE_FREQUENCY_HEAD, SUBPIXEL_FREQUENCY_HEAD, FEATURE_READOUT_HEAD,
                    SOURCE_RASTER_HEAD, PIXEL_ATTRIBUTES_HEAD, SPARSE_CONTEXT_HEAD, EVENT_APPEARANCE_HEAD)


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


class MultiscaleFrequencyAdapter(nn.Module):
    """Inject directional event bands at two refinement levels and the final raster."""

    def __init__(self, width):
        super().__init__()
        self.shallow = nn.Conv2d(5, 8, 3, padding=1, bias=False)
        self.residuals = nn.ModuleList(nn.Conv2d(24, width, 1, bias=False) for _ in range(3))
        for residual in self.residuals:
            nn.init.zeros_(residual.weight)

    def bands(self, events):
        return haar_high_bands(self.shallow(events))

    def forward(self, bands, level, size):
        if bands.shape[-2] >= size[0] and bands.shape[-1] >= size[1]:
            # Retain both extrema of each signed band instead of averaging them away.
            positive = F.adaptive_max_pool2d(bands, size)
            negative = -F.adaptive_max_pool2d(-bands, size)
            pooled = torch.where(positive.abs() >= negative.abs(), positive, negative)
        else:
            pooled = F.interpolate(bands, size, mode='bilinear', align_corners=False)
        return self.residuals[level](pooled)


class SourceRasterColor(nn.Module):
    """Decode a local logit residual from frozen features and event details."""

    def __init__(self, width):
        super().__init__()
        self.context = nn.Conv2d(width + 15, 16, 3, padding=1)
        self.detail = nn.Conv2d(16, 16, 3, dilation=2, padding=2)
        self.residual = nn.Conv2d(16, 4, 1)
        self.blend_donor = None
        self.blend_fraction = 0.
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def configure_blend(self, state=None, fraction=0.):
        self.blend_donor = None
        self.blend_fraction = fraction
        if state is not None:
            if not 0. <= fraction <= 1.:
                raise ValueError('A source logit blend must be a convex combination')
            donor = SourceRasterColor(self.context.in_channels - 15).to(self.context.weight)
            donor.load_state_dict(state)
            self.blend_donor = donor.eval().requires_grad_(False)

    def local_logits(self, inputs):
        context = F.gelu(self.context(inputs))
        return F.pixel_shuffle(self.residual(context + F.gelu(self.detail(context))), 2)

    def forward(self, features, events):
        inputs = torch.cat((F.avg_pool2d(features, 2), haar_high_bands(events)), 1)
        logits = self.local_logits(inputs)
        if self.blend_donor is None or self.blend_fraction == 0.:
            return logits
        donor = self.blend_donor.local_logits(inputs)
        if self.blend_fraction == 1.:
            return donor
        return logits.float().lerp(donor.float(), self.blend_fraction).to(logits.dtype)


class SubpixelGaussianCandidates(nn.Module):
    """Detect continuous 2D candidates without changing the original octree membership."""

    def __init__(self, width, same_surface=False):
        super().__init__()
        self.same_surface = same_surface
        self.heatmap = nn.Conv2d(width, 9, 1)
        nn.init.zeros_(self.heatmap.weight)
        nn.init.zeros_(self.heatmap.bias)

    def forward(self, dense, color, intrinsic, pose, depth, camera_wh=(224, 168)):
        height, width = dense.shape[-2:]
        y, x = torch.meshgrid(torch.arange(height, device=dense.device, dtype=torch.float32),
                              torch.arange(width, device=dense.device, dtype=torch.float32), indexing='ij')
        pixel = torch.stack((x, y), -1)[None]
        bins = pixel.new_tensor([-.5, 0, .5])
        by, bx = torch.meshgrid(bins, bins, indexing='ij')
        heatmap = self.heatmap(dense).float().softmax(dim=1)
        if self.same_surface:
            weights = heatmap.reshape(len(dense), 3, 3, height, width)
            offset = .5 * torch.stack((weights[:, :, 2].sum(1) - weights[:, :, 0].sum(1),
                                       weights[:, 2].sum(1) - weights[:, 0].sum(1)), dim=-1)
        else:
            offset = heatmap.permute(0, 2, 3, 1) @ torch.stack((bx.flatten(), by.flatten()), -1)

        depth = depth.flatten(0, 1).float()
        intrinsic, pose = intrinsic.flatten(0, 1).float(), pose.flatten(0, 1).float()
        moved = pixel + offset
        size = pixel.new_tensor([width, height])
        moved = moved.clamp_min(0).minimum(size - 1)
        # A linearly interpolated point across an occlusion is not a measured surface.
        # Reject cross-surface neighbors when interpolating metric depth.
        corner = moved.floor().long()
        fraction = moved - corner
        sampled = torch.zeros_like(depth)
        normalization = torch.zeros_like(depth)
        flat_depth = depth.flatten(1)
        depth_limit = .05 + .01 * depth
        if self.same_surface:
            values = torch.cat((dense, color), dim=1)
            interpolated_residual = torch.zeros_like(values)
            flat_values = values.flatten(2)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            ix = (corner[..., 0] + dx).clamp_max(width - 1)
            iy = (corner[..., 1] + dy).clamp_max(height - 1)
            index = (iy * width + ix).flatten(1)
            neighbor = flat_depth.gather(1, index).reshape_as(depth)
            weight = (fraction[..., 0] if dx else 1 - fraction[..., 0]) * (
                fraction[..., 1] if dy else 1 - fraction[..., 1])
            valid = torch.isfinite(neighbor) & (neighbor > 0) & ((neighbor - depth).abs() <= depth_limit)
            weight = torch.where(valid, weight, 0.)
            sampled = sampled + torch.where(valid, neighbor - depth, 0.) * weight
            normalization = normalization + weight
            if self.same_surface:
                neighbor_values = flat_values.gather(2, index[:, None].expand_as(flat_values)).reshape_as(values)
                interpolated_residual = interpolated_residual + (neighbor_values - values) * weight[:, None]
        safe_norm = normalization.clamp_min(1e-8)
        delta_depth = sampled / safe_norm
        if self.same_surface:
            # Starting from the source pixel preserves exact identity at zero displacement.
            descriptor, sampled_color = (values + interpolated_residual / safe_norm[:, None]).split(
                (dense.shape[1], color.shape[1]), dim=1)
        else:
            grid = (moved + .5) * (2 / size) - 1
            descriptor = F.grid_sample(dense.float(), grid, padding_mode='border', align_corners=False)
            sampled_color = F.grid_sample(color, grid, padding_mode='border', align_corners=False)
        coarse = (pixel + .5) * (pixel.new_tensor(camera_wh) / size) - .5
        focal = intrinsic[:, None, None, (0, 1), (0, 1)].clamp_min(1)
        principal = intrinsic[:, None, None, :2, 2]
        ray = (coarse - principal) / focal
        delta_ray = ((moved - pixel) * (pixel.new_tensor(camera_wh) / size)) / focal
        delta_xy = delta_ray * (depth + delta_depth)[..., None] + ray * delta_depth[..., None]
        local = torch.cat((delta_xy, delta_depth[..., None]), dim=-1)
        world = local.reshape(len(pose), -1, 3) @ pose[:, :3, :3].transpose(-1, -2)
        return descriptor, sampled_color, world


class EventAppearance(nn.Module):
    """Predict source grayscale corrections from events, camera rays and depth."""

    def __init__(self, width=24):
        super().__init__()
        self.stem = nn.Conv2d(20, width, 3, padding=1)
        self.context = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, dilation=2, padding=2), nn.GELU())
        self.logit = nn.Conv2d(width, 16, 1)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)

    def forward(self, appearance, intrinsic, depth, camera_wh):
        # The working raster can differ from the DVLT camera grid. Sample
        # quarter-resolution rays at the centers of the pooled raster cells.
        height, width = appearance.shape[-2:]
        pooled = F.avg_pool2d(appearance, 4)
        rows, cols = pooled.shape[-2:]
        y = (torch.arange(rows, device=appearance.device) + .5) * (4 * camera_wh[1] / height) - .5
        x = (torch.arange(cols, device=appearance.device) + .5) * (4 * camera_wh[0] / width) - .5
        intrinsic = intrinsic.reshape(-1, 3, 3).float()
        ray_x = ((x - intrinsic[:, 0, 2, None]) / intrinsic[:, 0, 0, None]).unsqueeze(1).expand(-1, rows, -1)
        ray_y = ((y - intrinsic[:, 1, 2, None]) / intrinsic[:, 1, 1, None]).unsqueeze(2).expand(-1, -1, cols)
        log_depth = depth.reshape(-1, 1, height, width).float().clamp(.01, 200.).nan_to_num(nan=1.).log()
        geometry = torch.cat((ray_x[:, None], ray_y[:, None], F.avg_pool2d(log_depth, 4)), dim=1)
        features = F.gelu(self.stem(torch.cat((pooled, geometry), dim=1)))
        context = F.interpolate(self.context(features), (rows, cols), mode='bilinear', align_corners=False)
        correction = F.pixel_shuffle(self.logit(features + context), 4)
        if correction.shape[-2:] != (height, width):
            correction = F.interpolate(correction, (height, width), mode='bilinear', align_corners=False)
        return correction


class VoxelNeighborhood(nn.Module):
    """Use occupied face neighbors to refine the descriptor of each output leaf."""

    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @staticmethod
    def mean_neighbors(grid, features, selected):
        if not len(selected):
            return features[selected]
        # Relative integer coordinates keep the key space small. Check each
        # axis before accepting a match so border cells cannot wrap.
        local = grid - grid.amin(0)
        dimensions = local.amax(0) + 1
        nx, ny, nz = dimensions.tolist()
        if nx * ny * nz > torch.iinfo(torch.int64).max:
            raise ValueError('Voxel neighborhood key exceeds int64')
        stride = grid.new_tensor((ny * nz, nz, 1))
        keys, order = (local * stride).sum(1).sort()
        centers = local[selected]
        total = features.new_zeros(len(selected), features.shape[-1])
        count = features.new_zeros(len(selected), 1)
        steps = torch.eye(3, device=grid.device, dtype=grid.dtype)
        for axis in steps.unbind():
            for sign in (-1, 1):
                neighbor = centers + sign * axis
                key = (neighbor * stride).sum(1)
                position = torch.searchsorted(keys, key).clamp_max(len(keys) - 1)
                present = ((neighbor >= 0) & (neighbor < dimensions)).all(1) & (keys[position] == key)
                total = total + features[order[position]].masked_fill(~present[:, None], 0.)
                count = count + present[:, None]
        return torch.where(count > 0, total / count.clamp_min(1), features[selected])

    def forward(self, grid, features, selected):
        own = features[selected]
        neighbor = self.mean_neighbors(grid, features, selected)
        return own + self.residual(torch.cat((own, neighbor - own), dim=1)).to(own.dtype)


class VoxelGaussianHead(nn.Module):
    """Reassemble recurrent features, fuse them spatially, then fuse in 3D."""

    voxel_size_m = .05

    def __init__(self, octree=False, per_pixel_color=False, center_color=False, voxel_size=None,
                 color_width=None, color_layers=1, color_frequency=False, color_residual=False,
                 leaf_position=False, subpixel=False, multiscale_frequency=False, feature_readout=False,
                 source_raster=False, surface_subpixel=False, pixel_attributes=False, sparse_context=False,
                 event_appearance=False):
        super().__init__()
        self.octree = octree
        self.per_pixel_color = per_pixel_color
        self.center_color = center_color
        self.fixed_pyramid = False
        if voxel_size is not None:
            self.voxel_size_m = float(voxel_size)
        width = 24
        self.neighborhood = VoxelNeighborhood(width) if sparse_context else None
        self.depth_features = nn.Conv2d(2, width, 3, padding=1) if pixel_attributes else None
        self.fusion_score = nn.Linear(width, 1, bias=False) if pixel_attributes else None
        if self.depth_features is not None:
            nn.init.zeros_(self.depth_features.weight)
            nn.init.zeros_(self.depth_features.bias)
            nn.init.zeros_(self.fusion_score.weight)
        self.projections = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.refine = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                          nn.Conv2d(width, width, 3, padding=1))
            for _ in range(4))
        self.appearance = nn.Conv2d(17, width, 3, padding=1)
        self.color_frequency = EventFrequencyGate() if color_frequency else None
        self.color_residual = EventFrequencyResidual() if color_residual else None
        self.leaf_position = nn.Linear(width, 1, bias=False) if leaf_position else None
        self.subpixel = SubpixelGaussianCandidates(width, same_surface=surface_subpixel) if subpixel else None
        self.multiscale_frequency = MultiscaleFrequencyAdapter(width) if multiscale_frequency else None
        self.source_raster = SourceRasterColor(width) if source_raster else None
        self.event_appearance = EventAppearance(width) if event_appearance else None
        self.feature_residual = None
        if feature_readout:
            self.feature_residual = nn.ModuleList(
                nn.Sequential(nn.Conv2d(width, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, width, 1))
                for _ in self.projections
            )
            for block in self.feature_residual:
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)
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
        colors, intrinsic, pose, depth, event_support, camera_wh = inputs
        with torch.autocast(centers.device.type, enabled=False):
            local = (centers[None] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
            projected = local @ intrinsic.transpose(-1, -2)
            z = local[..., 2]
            pixel = projected[..., :2] / z.clamp_min(1e-6)[..., None]
            # Intrinsics are on the DVLT grid; the maps cover the same extent
            # after half-pixel resizing. Nearest depth avoids interpolating
            # foreground and background into a surface that does not exist.
            grid = (pixel + .5) * pixel.new_tensor([2 / camera_wh[0], 2 / camera_wh[1]]) - 1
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
                view_geometry=None, allocation_detail=None, return_source_raster=False):
        ph, pw = pyramid[0].shape[-2:]
        camera_wh = (pw * 14, ph * 14)
        sizes = (((ph + 1) // 2, (pw + 1) // 2), (ph, pw), (2*ph, 2*pw), (4*ph, 4*pw))
        if self.fixed_pyramid:
            sizes = ((6, 8), (12, 16), (24, 32), (48, 64))
        fused = None
        adapter = self.multiscale_frequency
        bands = adapter.bands(appearance[:, -5:]) if adapter is not None else None
        for index, (patch, project, refine, size) in enumerate(zip(
                reversed(pyramid), self.projections, self.refine, sizes, strict=True)):
            level = F.interpolate(project(patch), size, mode='bilinear', align_corners=False)
            if fused is not None:
                level = level + F.interpolate(fused, size, mode='bilinear', align_corners=False)
            fused = level + refine(level)
            if adapter is not None and index >= 2:
                fused = fused + adapter(bands, index - 2, size)
        shallow = self.appearance(appearance)
        fused = shallow + F.interpolate(fused, appearance.shape[-2:], mode='bilinear', align_corners=False)
        if adapter is not None:
            fused = fused + adapter(bands, 2, appearance.shape[-2:])
        if self.depth_features is not None:
            if view_geometry is None or confidence is None:
                raise ValueError('Pixel attributes require source depth and confidence')
            z = view_geometry[2].reshape(-1,1,*appearance.shape[-2:]).float().nan_to_num(nan=1., posinf=1., neginf=1.).clamp_min(.01).log()
            z = (z - z.mean((-2,-1),keepdim=True)).clamp(-5,5)
            certainty = confidence.reshape_as(z).float().nan_to_num(posinf=0,neginf=0).clamp_min(0).log1p()
            fused = fused + self.depth_features(torch.cat((z, certainty),dim=1))
        dense = F.gelu(fused)
        color_map, color0, source_k = None, None, None
        if self.per_pixel_color:
            color_input = dense
            if self.color_frequency is not None:
                # EventDVLT appends five signed event bins to the appearance channels.
                color_input = F.gelu(fused + self.color_frequency(appearance[:, -5:], shallow))
            color_logits = self.color_head(color_input)
            if self.source_raster is not None:
                color_logits = color_logits + self.source_raster(dense, appearance[:, -5:])
            if self.event_appearance is not None:
                if view_geometry is None:
                    raise ValueError('Event appearance requires source intrinsics and predicted depth')
                intrinsic, _, depth, _ = view_geometry
                color_logits = color_logits + self.event_appearance(appearance, intrinsic, depth, camera_wh)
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
                sx, sy = appearance.shape[-1] / camera_wh[0], appearance.shape[-2] / camera_wh[1]
                source_k = base.clone()
                source_k[:, 0, 0] *= sx
                source_k[:, 0, 2] = (base[:, 0, 2] + .5) * sx - .5
                source_k[:, 1, 1] *= sy
                source_k[:, 1, 2] = (base[:, 1, 2] + .5) * sy - .5
        displacements = [None] * len(points)
        candidate_colors = [None] * len(points)
        if self.subpixel is not None:
            with torch.autocast(points.device.type, enabled=False):
                intrinsic, pose, depth, _ = view_geometry
                dense, sampled_color, offset = self.subpixel(dense.float(), color, intrinsic, pose, depth, camera_wh)
                displacements = offset.reshape_as(points)
                candidate_colors = sampled_color.reshape(len(points), -1)
        dense = dense.permute(0, 2, 3, 1).reshape(points.shape[0], -1, dense.shape[1])
        if self.octree:
            exchanges = []
            detail = [None] * len(points) if allocation_detail is None else allocation_detail
            views = torch.arange(appearance.shape[0] // points.shape[0], device=points.device)
            views = views.repeat_interleave(appearance.shape[-2] * appearance.shape[-1])
            boundaries = [None] * len(points) if boundary is None else boundary
            visibility = [None] * len(points)
            if view_geometry is not None:
                layout = (len(points), -1, *appearance.shape[-2:])
                intrinsic, pose, depth, event_support = view_geometry
                support = [None] * len(points) if event_support is None else event_support
                visibility = list(zip(color_map.reshape(layout), intrinsic, pose, depth, support,
                                      [camera_wh] * len(points), strict=True))
            scenes = [
                self.decode_octree(xyz[mask], features[mask], views[mask], conf[mask],
                                   None if score is None else score[mask],
                                   event_leaf_ranking, matched_leaf_budget,
                                   None if color_map is None else color_map[index][mask],
                                   None if color0 is None else color0[index],
                                   None if source_k is None else source_k[index], visibility[index],
                                   None if displacements[index] is None else displacements[index][mask],
                                   None if candidate_colors[index] is None else candidate_colors[index][mask],
                                   None if detail[index] is None else detail[index][mask], exchanges)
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
        if return_source_raster:
            if not self.per_pixel_color:
                raise ValueError('Source raster reporting requires a pixel color head')
            cloud['source_raster_color'] = color.reshape(len(points), -1, *color.shape[-2:])
        if allocation_detail is not None:
            cloud['leaf_exchanges'] = torch.tensor(exchanges, device=points.device)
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
                      color0=None, source_k=None, view_appearance=None, offsets=None, sampled_colors=None,
                      allocation_detail=None, exchanges=None):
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
        if allocation_detail is not None:
            from octree_allocation import cell_scores, exchange_leaves

            priorities = cell_scores(memberships, counts, views, confidence, allocation_detail)
            leaves, moves = exchange_leaves(coords, leaves, priorities)
            exchanges.append(moves)
        centers, fused, widths, base_colors = [], [], [], []
        pixel_logits = None
        if self.fusion_score is not None:
            pixel_logits = self.attributes(features).float()
            # Bounded log scores keep normalization stable on large leaves.
            pixel_weight = (3 * self.fusion_score(features).flatten().float().tanh()).exp()

        for factor, grid, ids, support, selected in zip((4, 2, 1), coords, memberships, counts, leaves, strict=True):
            count = len(support)
            sums = points.new_zeros(count).index_add_(0, ids, confidence)
            weighted = points.new_zeros(count, 3).index_add_(0, ids, points * confidence[:, None])
            mean = points.new_zeros(count, 3).index_add_(0, ids, points) / support[:, None]
            center = torch.where(sums[:, None] > 0, weighted / sums[:, None].clamp_min(1e-12), mean)
            if pixel_logits is None:
                features_by_cell = features.new_zeros(count, features.shape[-1]).index_add_(
                    0, ids, features) / support[:, None]
            else:
                mass = pixel_weight.new_zeros(count).index_add_(0, ids, pixel_weight).clamp_min(1e-8)
                features_by_cell = pixel_logits.new_zeros(count, pixel_logits.shape[-1]).index_add_(
                    0, ids, pixel_logits * pixel_weight[:,None]) / mass[:,None]
            rendered_center = center
            if offsets is not None:
                delta = points.new_zeros(count, 3).index_add_(0, ids, offsets * confidence[:, None])
                mean_delta = points.new_zeros(count, 3).index_add_(0, ids, offsets) / support[:, None]
                rendered_center = center + torch.where(sums[:, None] > 0, delta / sums[:, None].clamp_min(1e-12),
                                                       mean_delta)
            if member_weight is not None:
                # Heatmap expectation over fixed leaf members in world coordinates.
                # Preserve the original mean when all confidences in a leaf vanish.
                adjusted_mass = points.new_zeros(count).index_add_(0, ids, member_weight)
                adjusted_sum = points.new_zeros(count, 3).index_add_(0, ids, points * member_weight[:, None])
                rendered_center = torch.where(sums[:, None] > 0,
                                              adjusted_sum / adjusted_mass[:, None].clamp_min(1e-12),
                                              center)
            centers.append(rendered_center[selected])
            feature = (features_by_cell[selected] if self.neighborhood is None
                       else self.neighborhood(grid, features_by_cell, selected))
            fused.append(feature)
            widths.append(points.new_full((len(selected), 1), self.voxel_size_m * factor))
            if colors is not None:
                values = sampled_colors if sampled_colors is not None else colors
                if pixel_logits is None:
                    color_by_cell = values.new_zeros(count).index_add_(0, ids, values) / support
                else:
                    color_by_cell = values.new_zeros(count).index_add_(0, ids, values * pixel_weight) / mass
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
                                       None if colors is None else torch.cat(base_colors),
                                       predecoded=pixel_logits is not None)
        if budget is not None and budget < len(cloud['opacity']):
            keep = torch.argsort(cloud['opacity'].detach(), descending=True, stable=True)[:budget].sort().values
            cloud = {key: value[keep] for key, value in cloud.items()}
        return cloud

    def decode_attributes(self, centers, fused, voxel_size, base_color=None, *, predecoded=False):
        raw = fused if predecoded else self.attributes(fused).float()
        sizes, rotation, gray, opacity = raw.split((3, 4, 1, 1), dim=-1)
        quaternion = F.normalize(rotation + rotation.new_tensor([1., 0., 0., 0.]), dim=-1)
        if base_color is not None:
            gray = (base_color[:, None] + .25 * torch.tanh(gray)).clamp(0, 1)
        else:
            gray = gray.sigmoid()
        return dict(centers=centers, scales=sizes.clamp(-3, 3).exp() * (voxel_size / 2),
                    quats=quaternion, gray=gray, opacity=(opacity[:, 0] - 1).sigmoid())
