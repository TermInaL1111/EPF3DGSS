"""Paired fixed-intrinsics rotation fit. K uses zero-based pixel centers as in scene_voxels.lift."""
import torch
from torch.nn import functional as F
from event_dvlt import fit_scene_rays

def fixed_rotation(rays,k):
    h,w=rays.shape[-3:-1]
    ph,pw=h//14,w//14
    arr=F.interpolate(rays.float().permute(0,3,1,2),(ph,pw),mode='bilinear',align_corners=True)
    dirs=F.normalize(arr[:,:3].flatten(2).transpose(1,2).double(),dim=-1)
    v,u=torch.meshgrid(torch.linspace(0,h-1,ph,device=k.device,dtype=torch.float64),torch.linspace(0,w-1,pw,device=k.device,dtype=torch.float64),indexing='ij')
    pix=torch.stack([u,v,torch.ones_like(v)],-1).reshape(1,-1,3)
    local=F.normalize(pix@k.double().inverse().transpose(-1,-2),dim=-1)
    U,_,V=torch.linalg.svd(dirs.transpose(1,2)@local)
    sig=U.new_ones(len(U),3)
    sig[:,-1]=torch.linalg.det(U@V).sign()
    return ((U*sig[:,None])@V).float()

def variants(raw,k):
    c2w,cal=fit_scene_rays(raw,378,504,deterministic=True)
    p=c2w[0]
    ks=cal[0].clone()
    ks[:,:2,2]-=.5
    cams={'joint':p}
    for name,intrinsic in [('refit',ks),('fixed',k)]:
        m=p.clone()
        m[:,:3,:3]=fixed_rotation(raw['rays'][0],intrinsic)
        assert torch.equal(m[:,:3,3],p[:,:3,3])
        cams[name]=m
    return cams,ks

def test():
    from dvlt.common.rays import compute_world_rays
    k=torch.tensor([[368.,0.,242.],[0.,339.,173.],[0.,0.,1.]])
    kk=k.clone();kk[:2,2]+=.5
    r=torch.eye(4).repeat(1,2,1,1)
    r[0,1,:3,:3]=torch.tensor([[.8,0.,-.6],[0.,1.,0.],[.6,0.,.8]])
    r[0,1,:3,3]=torch.tensor([2.,-1.,.1])
    rays=compute_world_rays(r,kk.expand(1,2,3,3),378,504)
    torch.testing.assert_close(fixed_rotation(rays[0],k),r[0,:,:3,:3],atol=2e-6,rtol=2e-6)
if __name__=='__main__':test()
