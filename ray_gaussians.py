"""Direct event-conditioned Gaussians on source rays, without voxel assignment."""
import torch
from torch import nn
import torch.nn.functional as F

from voxel_gaussians import haar_high_bands

DETAIL_HEAD = 'ray_joint_detail'
FEEDBACK_HEADS = ('ray_joint_feedback_spatial', 'ray_joint_feedback')
REFINED_HEADS = ('ray_depth', 'ray_joint', DETAIL_HEAD, *FEEDBACK_HEADS)
GRAY_HEADS = ('ray_gray', 'ray_joint', DETAIL_HEAD, *FEEDBACK_HEADS)
LAYER_HEADS = ('ray_surface', 'ray_plane', 'ray_depth', *GRAY_HEADS)
BUDGET_HEAD = 'ray_single_budget'
RAY_HEADS = ('ray_heatmap', 'ray_frequency', BUDGET_HEAD, *LAYER_HEADS)


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU())


def pixel_grid(h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return torch.stack(((x + .5) / w, (y + .5) / h), -1)


def unproject(uv, depth, k, pose, wh):
    pixel = uv * wh - .5
    xy = (pixel - k[:, None, None, :2, 2]) / k.diagonal(dim1=-2, dim2=-1)[:, None, None, :2]
    local = torch.cat((xy, torch.ones_like(depth)), -1) * depth
    return local.flatten(1, 2) @ pose[:, :3, :3].transpose(1, 2) + pose[:, None, :3, 3]


class FrequencyDecoder(nn.Module):
    """Fuse temporal source tokens with directional high-frequency Q/K features."""

    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(conv(48, 64, 2), conv(64, 96, 2))
        self.frequency = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(144, 96, 1, bias=False),
                                       nn.GroupNorm(8, 96))
        self.qkv = nn.Linear(96, 288)
        self.project = nn.Linear(96, 96)
        self.ffn = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 96))
        self.skip_gate = nn.Sequential(conv(144, 32), nn.Conv2d(32, 1, 1), nn.Sigmoid())
        self.decode = nn.Sequential(conv(144, 64), conv(64, 48), nn.Conv2d(48, 35*4, 1), nn.PixelShuffle(2))

    def forward(self, features, views):
        n, _, h, w = features.shape
        bands = haar_high_bands(features)
        coarse = self.down(features)
        # Joint attention across source cameras and spatial locations.
        tokens = coarse.flatten(2).transpose(1, 2).reshape(n//views, -1, 96)
        freq = self.frequency(bands).flatten(2).transpose(1, 2).reshape_as(tokens)
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)

        def heads(tensor):
            return tensor.unflatten(-1, (4, 24)).transpose(1, 2)

        q = F.layer_norm(heads(q + freq), (24,))
        k = F.layer_norm(heads(k + freq), (24,))
        transfer = F.scaled_dot_product_attention(q, k, heads(v))
        tokens = tokens + self.project(transfer.transpose(1, 2).flatten(2))
        tokens = tokens + self.ffn(tokens)
        context = tokens.reshape(n, -1, 96).transpose(1, 2).reshape_as(coarse)
        context = F.interpolate(context, (h, w), mode='bilinear', align_corners=False)
        gate = F.interpolate(self.skip_gate(bands), (h, w), mode='bilinear', align_corners=False)
        decoded = self.decode(torch.cat((context, features * (1 + gate)), 1))
        return decoded.split((32, 2, 1), dim=1)


class RayGaussians(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(conv(19, 32, 2), conv(32, 48, 2))
        self.context = nn.Sequential(conv(96, 64), conv(64, 48))
        if kind != 'ray_frequency':
            self.detector = nn.Conv2d(48, 16, 3, padding=1)
            self.descriptor = nn.Sequential(conv(48, 48), nn.Conv2d(48, 32*4, 1), nn.PixelShuffle(2))
        else:
            self.frequency_decoder = FrequencyDecoder()
        self.attributes = nn.Sequential(conv(32, 32), nn.Conv2d(32, 9, 1))
        nn.init.normal_(self.attributes[-1].weight, std=.01)
        nn.init.zeros_(self.attributes[-1].bias)
        if kind in LAYER_HEADS:
            self.background = BackgroundLayer(kind)
        # Local RNG contexts keep branch initialization identical across ablations.
        if kind in REFINED_HEADS:
            with torch.random.fork_rng(devices=[]):
                self.disparity = ResidualDecoder(2)
        if kind in GRAY_HEADS:
            with torch.random.fork_rng(devices=[]):
                self.radiance = ResidualDecoder(16)
        if kind in FEEDBACK_HEADS:
            from event_voxel_feedback import CoarseVoxelFeedback

            self.coarse_feedback = CoarseVoxelFeedback(cross_view=kind == 'ray_joint_feedback')
        if kind == DETAIL_HEAD:
            self.detail_radiance = nn.Sequential(
                conv(48 + 4 * 5, 48), conv(48, 32), nn.Conv2d(32, 4, 1), nn.PixelShuffle(2))
            nn.init.zeros_(self.detail_radiance[-2].weight)
            nn.init.zeros_(self.detail_radiance[-2].bias)

    def forward(self, pyramid, appearance, points, valid, *, confidence, view_geometry, **kwargs):
        intrinsic, poses, source_depth, _ = view_geometry
        batch, views, h, w = source_depth.shape
        k = intrinsic.flatten(0, 1).float()
        pose = poses.flatten(0, 1).float()
        ph, pw = pyramid[0].shape[-2:]
        wh = k.new_tensor([pw*14, ph*14])
        depth = source_depth.reshape(-1, 1, h, w).float().nan_to_num(nan=0., posinf=0.).clamp_min(.001)
        conf = confidence.reshape_as(depth).float().nan_to_num(posinf=0.).clamp_min(0).log1p()
        events = self.encoder(torch.cat((appearance, depth.log(), conf), 1))
        context = self.context(torch.cat(pyramid, 1))
        features = events + F.interpolate(context, events.shape[-2:], mode='bilinear', align_corners=False)
        far_delta = gray_logits = None
        if self.kind in REFINED_HEADS:
            front, far_delta = self.disparity(features).float().chunk(2, dim=1)
            front = F.interpolate(front, (h, w), mode='bilinear', align_corners=False)
            depth = depth * (-.3 * front.tanh()).exp()
        if self.kind in GRAY_HEADS:
            gray_logits = F.pixel_shuffle(self.radiance(features).float(), 4)
        if self.kind == DETAIL_HEAD:
            fine_events = F.pixel_unshuffle(appearance[:, -5:], 2)
            radiance_context = F.interpolate(features, fine_events.shape[-2:], mode='bilinear', align_corners=False)
            gray_logits = gray_logits + self.detail_radiance(torch.cat((radiance_context, fine_events), 1)).float()
        grid_h = h * 5 // 8 if self.kind == BUDGET_HEAD else h // 2
        grid_w = w // 2
        grid = pixel_grid(grid_h, grid_w, k.device)
        if self.kind == 'ray_frequency':
            desc, shift, residual = self.frequency_decoder(features, views)
        with torch.autocast(k.device.type, enabled=False):
            features = features.float()
            if self.kind != 'ray_frequency':
                logits = F.pixel_shuffle(self.detector(features), 2)
                if self.kind == BUDGET_HEAD:
                    logits = F.interpolate(logits, (grid_h, grid_w), mode='bilinear', align_corners=False)
                weights = logits.softmax(1).permute(0, 2, 3, 1)
                offsets = k.new_tensor([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]])
                uv = grid + (weights @ offsets) / k.new_tensor([w, h])
                desc = F.grid_sample(self.descriptor(features), 2*uv-1, padding_mode='border', align_corners=False)
                z = F.grid_sample(depth, 2*uv-1, align_corners=False)
            else:
                uv = grid + shift.float().tanh().permute(0, 2, 3, 1) / k.new_tensor([w, h])
                sampled = F.grid_sample(depth, 2*uv-1, padding_mode='border', align_corners=False)
                z = sampled * (.15 * residual.float().tanh()).exp()
            centers = unproject(uv, z.permute(0, 2, 3, 1), k, pose, wh)
            size = z.flatten(2).transpose(1, 2) * (1.25 * wh[0] / w) / k[:, None, 0:1, 0]
        raw = self.attributes(desc).float().flatten(2).transpose(1, 2)
        scale, rotation, color, opacity = raw.split((3, 4, 1, 1), -1)
        if gray_logits is not None:
            prior = F.grid_sample(gray_logits, 2*uv-1, align_corners=False, padding_mode='border')
            color = color + prior.flatten(2).transpose(1, 2)
        quat = F.normalize(rotation + rotation.new_tensor([1., 0., 0., 0.]), dim=-1)
        count = views * grid_h * grid_w
        valid_raster = valid.float().reshape(-1, 1, h, w)
        if self.kind == BUDGET_HEAD:
            support = F.adaptive_avg_pool2d(valid_raster, (grid_h, grid_w)).reshape(batch, count)
        else:
            support = F.avg_pool2d(valid_raster, 2).reshape(batch, count)
        cloud = dict(centers=centers.reshape(batch, count, 3),
                    scales=(scale.clamp(-3, 3).exp()*size).reshape(batch, count, 3),
                    quats=quat.reshape(batch, count, 4), gray=color.sigmoid().reshape(batch, count, 1),
                    opacity=(opacity + 1).sigmoid().reshape(batch, count)*support,
                    gaussian_count=torch.full((batch,), count, device=k.device, dtype=torch.long))

        if self.kind in LAYER_HEADS:
            back = self.background(features, depth, k, pose, wh, batch, valid, far_delta, gray_logits)
            for key in back:
                cloud[key] = torch.cat((cloud[key], back[key]), dim=1)
            cloud['gaussian_count'] = cloud['gaussian_count'] + back['centers'].shape[1]
        if gray_logits is not None and kwargs.get('return_source_raster'):
            cloud['front_source_grid'] = (2 * uv.detach() - 1)
            cloud['source_raster_color'] = gray_logits.sigmoid().reshape(batch, views, h, w)
        if self.kind in REFINED_HEADS:
            cloud['render_depth'] = depth.reshape(batch, views, h, w)
        return cloud


class ResidualDecoder(nn.Module):
    """Use local details and a larger receptive field to predict an event prior."""
    def __init__(self, channels):
        super().__init__()
        self.down = nn.Sequential(conv(48, 64, 2), conv(64, 96, 2), conv(96, 96))
        self.predict = nn.Sequential(conv(144, 64), conv(64, 48), nn.Conv2d(48, channels, 1))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, features):
        context = F.interpolate(self.down(features), features.shape[-2:], mode='bilinear', align_corners=False)
        return self.predict(torch.cat((features, context), 1))


class BackgroundLayer(nn.Module):
    """Separate coarse geometry and texture decoders for disoccluded rays.

    Inspired by SHARP's surface and base-depth initializers. The second layer
    uses only predicted source depth and event features, including at test time.
    """
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.context = nn.Sequential(conv(48, 64, 2), conv(64, 64, 2), conv(64, 64))
        self.geometry = nn.Sequential(conv(112, 48), nn.Conv2d(48, 3, 1))
        self.texture = nn.Sequential(conv(112, 48), conv(48, 32), nn.Conv2d(32, 9, 1))
        for branch in (self.geometry, self.texture):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self, features, depth, k, pose, wh, batch, valid, far_delta, gray_logits):
        n, _, h, w = features.shape
        context = F.interpolate(self.context(features), (h, w), mode='bilinear', align_corners=False)
        fused = torch.cat((features, context), 1)
        delta = self.geometry(fused).float().permute(0, 2, 3, 1)
        attrs = self.texture(fused).float().flatten(2).transpose(1, 2)
        scale, rotation, gray, opacity = attrs.split((3, 4, 1, 1), -1)
        with torch.autocast(k.device.type, enabled=False):
            cell_far = F.max_pool2d(depth, 4, 4)
            if self.kind == 'ray_surface':
                anchor = F.max_pool2d(cell_far, 3, 1, 1)
            else:
                # One scene-dependent far plane per source, behind the local surface.
                far = cell_far.flatten(1).kthvalue(int(.95*h*w), dim=1).values
                plane = far[:, None, None, None]
                if far_delta is not None:
                    plane = plane * (-far_delta.tanh()).exp()
                anchor = torch.maximum(cell_far, plane)
            uv = pixel_grid(h, w, k.device) + .5*delta[..., :2].tanh()/k.new_tensor([w, h])
            if gray_logits is not None:
                prior = F.grid_sample(gray_logits, 2*uv-1, align_corners=False, padding_mode='border')
                gray = gray + prior.flatten(2).transpose(1, 2)
            z = anchor.permute(0, 2, 3, 1) * (1 + F.softplus(delta[..., 2:] - 2))
            centers = unproject(uv, z, k, pose, wh)
            size = z.flatten(1, 2) * (.625*wh[0]/w) / k[:, None, 0:1, 0]
            quat = F.normalize(rotation + rotation.new_tensor([1., 0., 0., 0.]), dim=-1)
            support = F.avg_pool2d(valid.float().reshape(n, 1, *depth.shape[-2:]), 4)
            return dict(centers=centers.reshape(batch, -1, 3),
                        scales=(size * scale.clamp(-3, 3).exp()).reshape(batch, -1, 3),
                        quats=quat.reshape(batch, -1, 4), gray=gray.sigmoid().reshape(batch, -1, 1),
                        opacity=opacity.sigmoid().reshape(batch, -1)*support.reshape(batch, -1))
