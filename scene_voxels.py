"""Occupancy-native Gaussian decoder. One map, variable voxel count, no pixel GS branch."""
import torch
from torch import nn
import torch.nn.functional as F
from dvlt.common.rotation import mat_to_quat
from event_dvlt import fit_scene_rays
from event_transport import transport

def block(cin,cout,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.GroupNorm(8,cout),nn.SiLU())

def rotmul(a,b):
    s,v=a[...,:1],a[...,1:]
    t,w=b[...,:1],b[...,1:]
    return torch.cat((s*t-(v*w).sum(-1,keepdim=True),s*w+t*v+torch.linalg.cross(v.expand_as(w),w)),-1)

@torch.no_grad()
def lift(depth,poses,k):
    h,w=120,160
    z=F.interpolate(depth[:,None],(h,w),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
    v,u=torch.meshgrid(torch.arange(h,device=k.device),torch.arange(w,device=k.device),indexing='ij')
    p=torch.stack(((u+.5)*504/w-.5,(v+.5)*378/h-.5,torch.ones_like(u)),dim=2).reshape(-1,3)
    rays=p@torch.linalg.inv(k).T
    xyz=(z*rays)@poses[:,:3,:3].transpose(1,2)+poses[:,None,:3,3]
    return xyz.reshape(-1,3),z.flatten()

@torch.no_grad()
def groups(xyz,z,poses,cap):
    # One shared coordinate system. Range bands use world position, not source identity.
    center=poses[:,:3,3].mean(0)
    med=z.median().clamp_min(1e-4)
    level=(torch.linalg.vector_norm(xyz-center,dim=-1).clamp_min(.25*med)/med).log2().round().long().clamp(-2,3)
    width=.016*med*torch.exp2(level.float())
    stride=1<<18
    base=xyz.new_tensor([stride*stride,stride,1],dtype=torch.long)
    for _ in range(12):
        cell=((xyz-center)/width[:,None]).floor().long()
        if (cell.abs()>=stride//2-1).any():raise ValueError('voxel coordinate out of bounds')
        packed=((cell+stride//2)*base).sum(1)+(level+2)*stride**3
        keys,idx,cnt=torch.unique(packed,sorted=True,return_inverse=True,return_counts=True)
        if len(cnt)<=cap:break
        width=width*max(1.1,(len(cnt)/cap)**.45)
    else:raise ValueError('voxel budget unreachable')
    n=len(cnt)
    # Counting distinct views prevents a dense, close observation dominating an entire cell.
    view=torch.arange(len(z),device=z.device)//(120*160)
    vi=idx*len(poses)+view
    vk,vid,mult=torch.unique(vi,return_inverse=True,return_counts=True)
    views=torch.bincount(vk//len(poses),minlength=n)
    offsets=torch.cat((base,-base))
    target=keys[:,None]+offsets
    ids=torch.searchsorted(keys,target).clamp_max(n-1)
    present=(keys[ids]==target)
    return idx,n,width,view,mult[vid],views,ids,present

def pool(x,idx,n):
    return x.new_zeros((n,x.shape[-1])).index_add_(0,idx,x)

class SurfaceBank(nn.Module):
    def __init__(self,cap=98304):
        super().__init__()
        self.cap=cap
        self.score=nn.Sequential(nn.Linear(52,32),nn.SiLU(),nn.Linear(32,1))
        self.embed=nn.Sequential(nn.Linear(48+3+3+4,80),nn.LayerNorm(80),nn.SiLU())
        self.neighbors=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,80))
        self.shape=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,6*11))
        self.color=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,6))
        for branch in (self.shape,self.color,self.score):
            nn.init.normal_(branch[-1].weight,std=.003)
            nn.init.zeros_(branch[-1].bias)
        self.register_buffer('layout',torch.tensor([[-.26,-.26,0],[.26,-.26,0],[-.26,.26,0],[.26,.26,0],
                                                    [0,0,0],[0,0,1.2]]))
        self.register_buffer('foot',torch.tensor([.36,.36,.36,.36,.64,1.1]))
        self.register_buffer('alpha',torch.tensor([.55,.55,.55,.55,-.6,-1.1]))
    def forward(self,feat,radiance,depth,conf,poses,k):
        xyz,z=lift(depth,poses,k)
        idx,n,width,view,mult,views,nbr,valid=groups(xyz,z,poses,self.cap)
        f=feat.permute(0,2,3,1).reshape(-1,48).float()
        color=F.avg_pool2d(radiance,4).reshape(-1,1)
        c=F.interpolate(conf[:,None],(120,160),mode='area').reshape(-1,1).float().clamp(0,100).log1p()
        count=pool(torch.ones_like(color),idx,n)
        rough=pool(xyz,idx,n)/count
        rel=(xyz-rough[idx])/width[:,None]
        logits=self.score(torch.cat((f,rel,c),1)).float()
        w=(logits.clamp(-4,4)+.35*c).exp()/mult[:,None]
        w=w/pool(w,idx,n)[idx].clamp_min(1e-7)
        features=pool(w*f,idx,n)
        mean=pool(w*xyz,idx,n)
        intensity=pool(w*color,idx,n)
        residual=color-intensity[idx]
        pos=(xyz-mean[idx])/width[:,None]
        spread=pool(w*pos.square(),idx,n)
        slope=pool(w*pos*residual,idx,n)/(spread+.08)
        var=pool(w*residual.square(),idx,n)
        stats=torch.cat([var,views.float().log1p()[:,None],count.log1p(),pool(w*c,idx,n)],-1)
        hidden=self.embed(torch.cat((features,spread,slope,stats),-1))
        affinity=valid.float()*(1+6*(intensity[nbr,0]-intensity).abs()).reciprocal()
        context=(hidden[nbr]*affinity[:,:,None]).sum(1)/affinity.sum(1,keepdim=True).clamp_min(1)
        hidden=hidden+self.neighbors(torch.cat((hidden,context),1))
        delta,sigma,quat,opacity=self.shape(hidden).float().reshape(n,6,11).split((3,3,4,1),-1)
        adjust=self.color(hidden).float()
        with torch.no_grad():
            order=torch.arange(len(z),device=z.device)
            lead=order.new_full((n,),len(z)).scatter_reduce_(0,idx,order,'amin')
            # Only the basis uses a representative camera. Position, shape, color are fused.
            axes=poses[view[lead],:3,:3]
            rotation=mat_to_quat(poses[:,:3,:3]).roll(1,-1)[view[lead]]
            size=width[lead,None,None]
        offset=(self.layout+.45*delta.tanh())@axes.transpose(1,2)
        centers=mean[:,None]+size*offset
        scales=size*self.foot[None,:,None]*sigma.clamp(-2.2,2.2).exp()
        local=F.normalize(quat+quat.new_tensor([1.,0.,0.,0.]),dim=-1)
        rotations=rotmul(rotation[:,None],local)
        prior=intensity+.75*(offset*slope[:,None]).sum(-1).clamp(-.25,.25)
        gray=torch.sigmoid(torch.logit(prior.clamp(.01,.99))+1.5*adjust.tanh())
        return dict(centers=centers.reshape(1,-1,3),scales=scales.reshape(1,-1,3),
                    quats=rotations.reshape(1,-1,4),opacity=(opacity[...,0]+self.alpha).sigmoid().reshape(1,-1),
                    gray=gray.reshape(1,-1,1),voxels=n,observations=len(z),multi=(views>=2).float().mean(),
                    consistency=var.mean(),gaussian_count=n*6)

class SceneDecoder(nn.Module):
    """Convert endpoint event evidence to a single sparse surface representation."""
    def __init__(self,graph):
        super().__init__()
        self.graph=graph
        self.tap=nn.ModuleList(nn.Sequential(nn.LayerNorm(768),nn.Linear(768,24)) for _ in range(4))
        self.scene=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,2))
        self.encoder=nn.Sequential(block(10,32,2),block(32,48,2),block(48,48))
        self.geometry=nn.Sequential(block(96+2,64),block(64,48))
        self.fuse=nn.Sequential(block(96,64),block(64,48))
        self.readout=nn.Sequential(block(48,32),nn.Conv2d(32,16,1),nn.PixelShuffle(4))
        for module in (self.readout[-2],self.scene[-1]):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        self.bank=SurfaceBank()

    def forward(self,features,voxel,intervals,depth,conf,poses,k):
        v=len(depth)
        base,temporal,_,gain=transport(intervals,depth,poses,k,self.graph)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            taps=torch.cat([layer(x) for layer,x in zip(self.tap,features,strict=True)],-1)
            mean=taps.float().mean(1)
            stats=torch.cat([mean.mean(0),mean.std(0,unbiased=False)])
            offset,contrast=self.scene(stats).float().unbind()
            event=self.encoder(torch.cat((voxel.asinh(),base,temporal),1))
            prior=taps.transpose(1,2).reshape(v,96,27,36)
            aux=F.interpolate(torch.stack((depth.clamp_min(.001).log(),conf.clamp(0,100).log1p()),1),(27,36),mode='area')
            context=F.interpolate(self.geometry(torch.cat((prior,aux),1)),(120,160),mode='bilinear',align_corners=False)
            fused=self.fuse(torch.cat((context,event),1))
            detail=self.readout(fused).float()
        # Relative log illumination provides structure. Only a learned prior sets absolute intensity.
        radiance=torch.sigmoid(1.9*base*(1+.5*contrast.tanh())-.34+.8*offset.tanh()+1.4*detail.tanh())
        pred=self.bank(fused,radiance,depth,conf,poses,k)
        pred.update(source=radiance[:,0],gain=gain)
        return pred

@torch.no_grad()
def frozen_geometry(net,voxel):
    n=len(voxel)
    states=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        t,pos,_=net.geometry(voxel[None],voxel.new_zeros((1,n,32,96,128)),steps=16,feature_states=states,image_size=(378,504))
        raw=net.backbone._decode(t,378,504,1,n,pos)
    camera=fit_scene_rays(raw,378,504,deterministic=True)[0][0].float()
    camera=torch.linalg.solve(camera[:1],camera)
    depth,conf=raw['depth'][0,...,0].float(),raw['depth_conf'][0].float()
    assert depth.shape==conf.shape==(n,378,504)
    return [x[:,net.backbone.patch_start_idx:] for x in states],depth,conf,camera
