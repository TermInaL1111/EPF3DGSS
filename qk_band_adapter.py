"""Event frequency residuals for the late global DVLT query/key projections."""

import torch
from torch import nn
from torch.nn import functional as F

from voxel_gaussians import haar_high_bands


BANDS = ('lowpass', 'highpass')
STUDY_ARMS = ('original', *BANDS)


def check_frozen_adapters(original, candidate, band):
    """Confirm that only Q/K tensors were added to the registered Event-DVLT."""
    prefix = 'qk_adapter.'
    extra = {key for key in candidate if key.startswith(prefix)}
    expected = {prefix + 'projection.0.weight', prefix + 'projection.2.weight'}
    if (band not in BANDS or extra != expected or candidate.keys() - extra != original.keys()
            or any(not torch.equal(value, candidate[key]) for key, value in original.items())):
        raise ValueError(f'{band}: a frozen Event-DVLT tensor or the Q/K layout changed')


class QKBandAdapter(nn.Module):
    def __init__(self, band, width):
        super().__init__()
        if band not in BANDS:
            raise ValueError(f'Unsupported Q/K frequency band: {band}')
        self.band = band
        self.projection = nn.Sequential(nn.Conv2d(15, 32, 1, bias=False), nn.GELU(),
                                        nn.Conv2d(32, width, 1, bias=False))
        nn.init.zeros_(self.projection[-1].weight)

    def forward(self, voxel, grid, special_tokens):
        batch, views = voxel.shape[:2]
        raster = F.interpolate(voxel.flatten(0, 1).float().asinh(), (168, 224), mode='area')
        if self.band == 'highpass':
            bands = haar_high_bands(raster)
            high = F.adaptive_max_pool2d(bands, grid)
            low = -F.adaptive_max_pool2d(-bands, grid)
            pooled = torch.where(high.abs() >= low.abs(), high, low)
        else:
            ll = F.avg_pool2d(raster, 2)
            pooled = torch.cat((F.adaptive_avg_pool2d(ll, grid), F.adaptive_max_pool2d(ll, grid),
                                -F.adaptive_max_pool2d(-ll, grid)), dim=1)
        patch = .5 * self.projection(pooled).tanh().flatten(2).transpose(1, 2)
        patch = F.pad(patch, (0, 0, special_tokens, 0))
        return patch.reshape(batch, views * patch.shape[1], patch.shape[2])


def projected_qkv(attention, inputs, residual):
    batch, tokens, _ = inputs.shape
    heads, head_dim = attention.num_heads, attention.head_dim
    packed = attention.qkv(inputs).reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = packed.unbind(0)
    q, k = attention.q_norm(q), attention.k_norm(k)
    delta = residual.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
    return q + delta.to(q.dtype), k + delta.to(k.dtype), v


def global_attention(attention, inputs, residual):
    if attention.rope is not None or not attention.fused_attn:
        raise ValueError('Q/K band injection requires fused global attention without rotary positions')
    q, k, v = projected_qkv(attention, inputs, residual)
    out = F.scaled_dot_product_attention(q, k, v,
                                         dropout_p=attention.attn_drop.p if attention.training else 0.)
    out = out.transpose(1, 2).reshape_as(inputs)
    return attention.proj_drop(attention.proj(out))
