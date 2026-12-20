"""Post-selection diagnostics on float renders. No targets enter map construction."""
import torch
import numpy as np
from gsplat import rasterization
from sharp_terms import assess,correction
from transfer_voxels import CLOUD
from evaluate_inceventgs_pair import orientation_similarity,query_in_method_frame

def direction_mask(data,device):
    # GT rotations are only used to stratify the errors on a single fixed mask across all arms.
    u,v=torch.meshgrid(torch.arange(640,device=device)+.5,torch.arange(480,device=device)+.5,indexing='xy')
    p=torch.stack([u,v,torch.ones_like(v)],-1).reshape(-1,3)
    def t(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
    rays=p@t(data['outK']).inverse().T
    masks=[]
    for q in t(data['queries']):
        xyz=rays@q[:3,:3].T
        projected=xyz[None]@t(data['ref'])[:,:3,:3]@t(data['k']).T
        grid=(projected[...,:2]/projected[...,2:].clamp_min(.0001)+.5)/p.new_tensor([504,378])
        masks.append((((grid-.5).abs().amax(-1)<.5)&(projected[...,2]>0)).any(0).view(480,640))
    return torch.stack(masks)

def evaluate_diagnostics(cloud,n,qs,kr,gt,data=None,est=None):
    k=torch.as_tensor(kr,device='cuda',dtype=torch.float32)[None]
    def raster(q,count):
        attr=[cloud[key][0,:count].contiguous() for key in CLOUD]
        vals=[]
        for a in torch.as_tensor(np.asarray(q),device='cuda',dtype=torch.float32):
            img,alpha,_=rasterization(*attr,a.inverse()[None],k,gt.shape[2],gt.shape[1],packed=False,eps2d=.25)
            vals.append(torch.stack([img[0,...,0].clamp(0,1),alpha[0,...,0]]))
        return torch.stack(vals).unbind(1)
    image,alpha=raster(qs,None)
    has_far=n!=cloud['centers'].shape[1]
    front,fg=raster(qs,n) if has_far else (image,alpha)
    out=dict(alpha=float(alpha.mean()),foreground=float(fg.mean()),holes=float((fg<.1).float().mean()),
             full=assess(image,gt))
    if data is None:return out
    mask=direction_mask(data,gt.device)
    out['in_fov']=float(mask.float().mean())
    for tag,x in [('front',front),('constant',front+.5*(1-fg)),('full',image)]:
        if tag!='full':out[tag]=assess(x,gt)
        corr,_=correction(x,gt)
        for name,b in [('in',mask),('out',~mask)]:
            if not b.any():continue
            psnr=lambda y:float(-10*torch.log10(((y[b]-gt[b])**2).mean().clamp_min(1e-12)))
            out[tag][name]=dict(raw=psnr(x),cal=psnr(corr),fg=float(fg[b].mean()))
    try:
        s,r,b,_=orientation_similarity(est,data['ref'])
    except ValueError:
        out['orientation_oracle']=None
    else:
        q=query_in_method_frame(data['queries'],r,b,s)
        alt,_=raster(q,None)
        out['orientation_oracle']=assess(alt,gt)
    return out
