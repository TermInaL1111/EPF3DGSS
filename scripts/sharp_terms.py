"""Location-sensitive sharpness, separate from contrast. Operates on batches of grayscale maps."""
import torch
from torch.nn import functional as F

def gradient(x):
    a=x.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
    return F.conv2d(x[:,None],torch.stack([a,a.T])[:,None])
def metric(pred,gt):
    x,y=gradient(pred),gradient(gt)
    def energy(q):return q.square().sum(1)
    a,b=energy(x),energy(y)
    def edges(q):
        # 10% largest gradients per frame. Ignore flat ties.
        vals=q.flatten(1)
        ids=vals.topk(max(1,vals.shape[1]//10),sorted=False).indices
        return (torch.zeros_like(vals).scatter_(1,ids,1).view_as(q)*(q>1e-10))
    def norm(t):return t.flatten(1).sum(1)
    def overlap(t,r):return norm(t*F.max_pool2d(r[:,None],3,1,1)[:,0])/norm(t).clamp_min(1)
    u,v=edges(a),edges(b)
    p,r=overlap(u,v),overlap(v,u)
    return dict(grad_cosine=norm((x*y).sum(1))/(norm(a)*norm(b)).clamp_min(1e-12).sqrt(),
                edge_f1=2*p*r/(p+r).clamp_min(1e-9),energy_ratio=(norm(a)/norm(b).clamp_min(1e-9)).sqrt())
def correction(pred,gt):
    x=((pred.clamp(0,1)*255).byte().double()/255).pow(2.2).add(.1).log()
    y=gt.double().pow(2.2).add(.1).log()
    xc=x-x.mean()
    slope=(xc*(y-y.mean())).mean()/xc.square().mean().clamp_min(1e-14)
    z=((xc*slope+y.mean()).exp()-.1).clamp_min(0).pow(1/2.2)
    return z.float(),slope
@torch.no_grad()
def assess(pred,gt):
    z,slope=correction(pred,gt)
    psnr=lambda x:-10*((x-gt).square().mean().clamp_min(1e-12)).log10()
    vals=metric(z.clamp(0,1),gt)
    return dict(psnr=float(psnr(pred)),cal=float(psnr(z)),slope=float(slope),**{k:float(v.mean()) for k,v in vals.items()})
