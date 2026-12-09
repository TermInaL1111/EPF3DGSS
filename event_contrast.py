"""Source-interval event counts and scale-free contrast supervision."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def signed_event_counts(packet, shape):
    height, width = shape
    x, y, timestamps, polarity = packet[:, np.isfinite(packet).all(axis=0)]
    x, y = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    in_frame = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not np.isin(polarity, (0, 1)).all() or np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError('Unexpected polarity encoding or event ordering')
    ids = y[in_frame] * width + x[in_frame]
    counts = np.bincount(ids, weights=2. * polarity[in_frame] - 1., minlength=width * height)
    return counts.reshape(height, width), int(in_frame.sum())


def normalized_contrast_loss(source_images, counts):
    values = F.interpolate(source_images[:, None].float(), counts.shape, mode='area')[:, 0] * 255
    knee = 20.
    log_values = torch.where(values < knee, values * (math.log(knee) / knee), values.clamp_min(knee).log())
    delta = log_values[1] - log_values[0]
    mask = counts != 0
    selected = delta[mask]
    observed = counts[mask]
    if not selected.numel():
        return delta.sum() * 0
    # Compare shape and polarity without fitting a camera contrast threshold.
    # The floor bounds derivatives when both renders are nearly constant.
    scale = selected.square().mean().clamp_min(.02 ** 2).sqrt()
    observed_scale = observed.square().mean().sqrt()
    return F.smooth_l1_loss(selected / scale, observed / observed_scale, beta=.5)
