"""Use the released E2VID network to infer source intensity from event packets."""

import numpy as np
import torch


class E2VIDSourceIntensity:
    def __init__(self, checkpoint, device):
        from model.model import E2VIDRecurrent
        from utils.inference_utils import (
            CropParameters,
            events_to_voxel_grid_pytorch,
        )

        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['arch'] != 'E2VIDRecurrent':
            raise ValueError('Expected the released recurrent E2VID model')
        self.device = torch.device(device)
        self.model = E2VIDRecurrent(state['model']).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(state['state_dict'], strict=True)
        self.voxelize = events_to_voxel_grid_pytorch
        self.width, self.height = 640, 480
        self.crop = CropParameters(self.width, self.height, self.model.num_encoders)

    @torch.inference_mode()
    def __call__(self, packet, *, history=()):
        # Each source has independent state. Warm it with earlier packets in order.
        recurrent = None
        estimate = None
        for x, y, time, polarity in (*history, packet):
            valid = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
            events = np.stack((time[valid], x[valid], y[valid], polarity[valid]), axis=1)
            if len(events) < 3:
                continue
            times = events[:, 0]
            cuts = np.searchsorted(times, np.linspace(times[0], times[-1], 4)[1:-1])
            for chunk in np.split(events, cuts):
                if not len(chunk):
                    continue
                grid = self.voxelize(chunk.copy(), self.model.num_bins, self.width, self.height,self.device)
                mask = grid != 0
                count = mask.sum().clamp_min(1)
                mean = grid.sum() / count
                variance = grid.square().sum() / count - mean.square()
                normalized = (grid - mean) * mask * variance.clamp_min(1e-12).rsqrt()
                estimate, recurrent = self.model(self.crop.pad(normalized[None]), recurrent)
        if estimate is None:
            return torch.full((self.height, self.width), .5, device=self.device)
        return estimate[0, 0, self.crop.iy0:self.crop.iy1, self.crop.ix0:self.crop.ix1]
