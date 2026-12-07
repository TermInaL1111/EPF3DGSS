"""CPU regression for pixel-center, visibility and nonzero subpixel offsets."""
import numpy as np
import torch

from dsec_data import resize_intrinsics
from voxel_gaussians import SubpixelGaussianCandidates, VoxelGaussianHead


def check():
    torch.manual_seed(11)
    base = np.array([[180.,0.,110.2],[0.,175.,83.4],[0.,0.,1.]])
    pose = torch.eye(4)[None]
    points = torch.tensor([[-.5,-.5,2.],[.25,.25,2.],[0.,0.,2.]])
    colors = torch.rand(1,6,8)
    depth = torch.full_like(colors,2.)
    dense = torch.stack([colors,1-colors],1)
    sub = SubpixelGaussianCandidates(2,same_surface=True)
    with torch.no_grad():
        sub.heatmap.bias[5] = 2
    outputs = []
    for wh in [(224,168),(504,378)]:
        k = resize_intrinsics(base,(224,168),wh)
        np.testing.assert_allclose(resize_intrinsics(k,wh,(640,480)),resize_intrinsics(base,(224,168),(640,480)))
        k = torch.from_numpy(k).float()[None]
        observed = VoxelGaussianHead.visibility_color(points,.1,torch.zeros(3),(colors,k,pose,depth,None,wh))
        _, _, delta = sub(dense,colors[:,None],k[None],pose[None],depth[:,None],wh)
        assert observed.min()>0 and delta.abs().max()>0
        outputs.append((observed,delta))
    for a,b in zip(*outputs):
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)


if __name__ == '__main__':
    check()
