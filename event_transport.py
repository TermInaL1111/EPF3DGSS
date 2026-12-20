"""Source-only log intensity transport. No target images or per-scene learned updates."""
import torch
import torch.nn.functional as F

def reduce_grid(x,size):
    return F.interpolate(x.float(),size,mode='area')

def integrate(counts):
    # counts [T-1,2,H,W], positive and negative counts per native pixel (area averaged).
    pos,neg=counts.unbind(1)
    delta=(pos-neg)
    # Keep support separate from the signed signal. Normalize contrast without labels.
    path=torch.cat((torch.zeros_like(delta[:1]),delta.cumsum(0)))
    path=path-path.mean(0,keepdim=True)
    gain=(.42/path.square().mean().clamp_min(1e-6).sqrt()).clamp(.035,.5)
    return (path*gain).clamp(-2.5,2.5),delta*gain,(pos+neg).log1p(),gain

def project_edges(depth,poses,k,size):
    # Project sample centers at several temporal baselines. Check depth from both views.
    h,w=size
    t=len(depth)
    d=reduce_grid(depth[:,None],size)[:,0]
    y,x=torch.meshgrid(torch.arange(h,device=d.device),torch.arange(w,device=d.device),indexing='ij')
    pix=torch.stack([(x+.5)*504/w-.5,(y+.5)*378/h-.5,torch.ones_like(x)],-1).reshape(-1,3)
    rays=pix@torch.linalg.inv(k).T
    world=d.reshape(t,-1,1)*(rays@poses[:,:3,:3].transpose(1,2))+poses[:,None,:3,3]
    ii=torch.arange(t,device=d.device)
    for skip in [1,2,4]:
        if skip>=t:continue
        for src,dst in [(ii[:-skip],ii[skip:]),(ii[skip:],ii[:-skip])]:
            cam=(world[src]-poses[dst,None,:3,3])@poses[dst,:3,:3]
            uvz=cam@k.T
            uv=(uvz[:,:,:2]/uvz[:,:,2:].clamp_min(1e-5)+.5)*k.new_tensor([w/504,h/378])
            inside=(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)&(cam[...,2]>.001)
            target=uv[...,0].long().clamp(0,w-1)+w*uv[...,1].long().clamp(0,h-1)
            actual=d[dst].flatten(1).gather(1,target)
            discrepancy=(actual-cam[...,2]).abs()/cam[...,2].clamp_min(.001)
            weight=torch.where(inside&(discrepancy<.18),1/(1+(discrepancy/.055).square()),0.)
            yield src,dst,target,weight

def solve_offsets(diff,depth,poses,k,size=(60,80),iters=16):
    # Unknown b is a single spatial field, shared in *sensor* coordinates.
    # With correspondence (i,p)->(j,q): b_p-b_q = D_j(q)-D_i(p).
    t=len(depth)
    h,w=size
    m=h*w
    D=reduce_grid(diff[:,None],size).reshape(t,m)
    ar=torch.arange(m,device=D.device)
    rows=[]
    for i,j,q,a in project_edges(depth,poses,k,size):
        rhs=D[j].gather(1,q)-D[i]
        rows.append((ar.expand_as(q),q,rhs,a*(q!=ar)))
    u,v,y,a=[torch.cat([r[k].reshape(-1) for r in rows]) for k in range(4)]
    def adj(x):
        return x.new_zeros(m).index_add_(0,u,x).index_add_(0,v,-x)
    def smooth(b):
        z=b.reshape(1,1,h,w)
        return (
            z*F.avg_pool2d(torch.ones_like(z),3,1,1)-F.avg_pool2d(z,3,1,1)).reshape(-1)*9
    b=D.new_zeros(m)
    for stage in range(2):
        weight=a if stage==0 else a*(1+((b[u]-b[v]-y)/.23).square()).rsqrt()
        support=D.new_zeros(m).index_add_(0,u,weight).index_add_(0,v,weight)
        lam=t*.025
        damping=t*.012
        def apply(x):
            return adj(weight*(x[u]-x[v]))+lam*smooth(x)+damping*x
        pre=(support+8*lam+damping).reciprocal()
        r=adj(weight*y)-apply(b)
        p=r*pre
        rz=(r*p).sum()
        for _ in range(iters):
            Ap=apply(p)
            step=rz/(p@Ap).clamp_min(1e-12)
            b=b+step*p
            r=r-step*Ap
            z=r*pre
            dot=r@z
            p=z+(dot/rz.clamp_min(1e-12))*p
            rz=dot
    b=(b-b.mean()).reshape(1,1,h,w)
    return b.clamp(-1.5,1.5),support.reshape(1,1,h,w)/(2*t)

@torch.no_grad()
def transport(counts,depth,poses,k,graph=True):
    with torch.autocast(depth.device.type,enabled=False):
        path,delta,activity,gain=integrate(counts.float())
        zero=path.new_zeros(1,1,60,80)
        bias,conf=solve_offsets(path,depth.float(),poses.float(),k.float()) if graph else (zero,zero)
        base=path[:,None]+F.interpolate(bias,path.shape[-2:],mode='bilinear',align_corners=False)
        # Padding explicitly marks first and last endpoints, with no invented interval.
        d=F.pad(torch.stack((delta.clamp(-3,3),activity),1),(0,0,0,0,0,0,1,1))
        return base,torch.cat((d[:-1],d[1:]),1),conf,gain
