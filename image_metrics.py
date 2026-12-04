"""Grayscale image metrics for project renders in the normalized [0,1] range."""
import torch
import torch.nn.functional as F


def gray_metrics(prediction, target, *, padded=False):
    """Return per-image PSNR and valid-window SSIM for tensors shaped [N,H,W]."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching [N,H,W] grayscale images')
    if min(prediction.shape[-2:]) < 11:
        raise ValueError('SSIM requires images at least 11 pixels across')
    prediction, target = prediction.float(), target.float()
    psnr = -10*(prediction-target).square().mean((-2,-1)).clamp_min(1e-12).log10()

    offsets = torch.arange(-5,6,device=prediction.device,dtype=prediction.dtype)
    window = (-offsets.square()/(2*1.5**2)).exp()
    window = window/window.sum()
    kernel = (window[:,None]*window[None,:])[None,None]
    x,y = prediction[:,None],target[:,None]
    mean_x,mean_y,mean_x2,mean_y2,mean_xy = F.conv2d(
        torch.cat([x,y,x.square(),y.square(),x*y]),kernel,padding=5 if padded else 0).chunk(5)
    var_x = (mean_x2-mean_x.square()).clamp_min(0)
    var_y = (mean_y2-mean_y.square()).clamp_min(0)
    covariance = mean_xy-mean_x*mean_y
    c1,c2 = .01**2,.03**2
    ssim = ((2*mean_x*mean_y+c1)*(2*covariance+c2) /
            ((mean_x.square()+mean_y.square()+c1)*(var_x+var_y+c2)))
    return psnr,ssim.mean((1,2,3))


def gray_photometric_oracle(prediction, target):
    """Measure the effect of using each target to fit offset and nonnegative contrast."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching [N,H,W] grayscale images')
    prediction, target = prediction.float(), target.float()
    dims = (-2, -1)
    pred_mean = prediction.mean(dims, keepdim=True)
    target_mean = target.mean(dims, keepdim=True)
    centered = prediction - pred_mean
    covariance = (centered * (target - target_mean)).mean(dims, keepdim=True)
    slope = (covariance / centered.square().mean(dims, keepdim=True).clamp_min(1e-12)).clamp_min(0)
    adjusted = (target_mean + centered).clamp(0, 1)
    affine = (target_mean + slope * centered).clamp(0, 1)
    return dict(offset_psnr=-10 * (adjusted - target).square().mean(dims).clamp_min(1e-12).log10(),
                affine_psnr=-10 * (affine - target).square().mean(dims).clamp_min(1e-12).log10(),
                offset=(target_mean - pred_mean).flatten(), contrast=slope.flatten(),
                prediction_mean=pred_mean.flatten(), target_mean=target_mean.flatten())


def masked_source_raster_metrics(prediction, target, valid):
    """Report sufficient statistics for pixel and finite-difference errors by view."""
    if prediction.shape != target.shape or target.shape != valid.shape or target.ndim != 3:
        raise ValueError('Expected matching [views, H, W] rasters and validity')
    residual = prediction.float() - target.float()
    result = {
        'pixels': valid.sum(dim=(-2, -1)),
        'squared_error': residual.square().masked_fill(~valid, 0).sum(dim=(-2, -1)),
    }
    for axis, pair, dim in (('horizontal', valid[..., 1:] & valid[..., :-1], -1),
                            ('vertical', valid[..., 1:, :] & valid[..., :-1, :], -2)):
        error = residual.diff(dim=dim).abs().masked_fill(~pair, 0)
        result[f'{axis}_pairs'] = pair.sum(dim=(-2, -1))
        result[f'{axis}_absolute_error'] = error.sum(dim=(-2, -1))
    return {key: value.tolist() for key, value in result.items()}


class PerceptualMetrics:
    """Compute the two LPIPS backbones used by the upstream evaluation code."""

    def __init__(self, device):
        import lpips

        self.models = {name: lpips.LPIPS(net=name).eval().requires_grad_(False).to(device)
                       for name in ('vgg','alex')}

    @staticmethod
    def inputs(prediction, target):
        # Public LPIPS takes RGB normalized to [-1,1]. Repeat grayscale channels.
        x = prediction[:,None].float().repeat(1,3,1,1)*2-1
        y = target[:,None].float().repeat(1,3,1,1)*2-1
        return x, y

    def vgg_loss(self, prediction, target):
        return self.models['vgg'](*self.inputs(prediction,target)).mean()

    @torch.no_grad()
    def __call__(self, prediction, target):
        x,y = self.inputs(prediction,target)
        return {f'lpips_{name}':float(model(x,y).mean()) for name,model in self.models.items()}
