"""Scene-level transfer. The only inference inputs are a calibrated monocular stream and frozen DVLT outputs."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from event_transport import transport,solve_offsets
from scene_voxels import SceneDecoder
from transfer_bank import AdaptiveBank

# (cross-camera queries, calibrated response, far layer, octree split)
ARMS={'control':(0,0,0,0),'fov':(1,0,0,0),'norm':(1,1,0,0),
      'far':(1,1,1,0),'adaptive':(1,1,1,1),'rawfull':(1,0,1,1),
      'band':(1,1,1,1),'sharp':(1,1,1,1)}
CLOUD=('centers','quats','scales','opacity','gray')

@torch.no_grad()
def response(voxel,ct,d,p,k):
    # Estimate long-run polarity imbalance after suppressing persistent isolated activity.
    total=ct.sum(1)
    avg=total.mean(0,keepdim=True)[None]
    peers=((25*F.avg_pool2d(avg,5,1,2)-avg)/24).clamp_min(0)[0]
    reliability=((3*peers+.8)/avg[0].clamp_min(.01)).clamp_max(1)
    weight=reliability.square()
    signed=ct[:,0]-ct[:,1]
    ratio=(signed*weight).sum()/(total*weight).sum().clamp_min(1)
    beta=ratio.clamp(-.32,.32)*((ratio.abs()-.025)/.065).clamp(0,1)
    corrected=(signed-beta*total)*weight
    # A robust scale estimated from sensor evidence. A few outliers cannot set the exposure.
    path=torch.cat([torch.zeros_like(corrected[:1]),corrected.cumsum(0)])
    path=path-path.mean(0,keepdim=True)
    sigma=path.square().mean(0).sqrt()
    rms=sigma.square().mean().sqrt()
    robust=sigma.clamp_max((2.5*sigma.mean()).clamp_min(.5)).square().mean().sqrt()
    gain=(.40/robust.clamp_min(.02)).clamp(.001,1.25)
    path=(gain*path).clamp(-2.5,2.5)
    bias,support=solve_offsets(path,d.float(),p.float(),k.float())
    base=path[:,None]+F.interpolate(bias,path.shape[-2:],mode='bilinear',align_corners=False)
    active=(gain*total*weight/.24).log1p()
    delta=F.pad(torch.stack(((corrected*gain).clamp(-3,3),active),1),(0,0,0,0,0,0,1,1))
    v=(voxel-beta*voxel.abs())*weight[None]
    # Only normalize the appearance branch. Geometric inputs and fitted rays remain identical across models.
    v=v*(.35/v.abs().clamp_max(10).square().mean().sqrt().clamp_min(.01)).clamp(.10,1.6)
    return v,base,torch.cat([delta[:-1],delta[1:]],1),gain,beta,rms

def directions(n):
    i=torch.arange(n,dtype=torch.float32)
    y=1-2*(i+.5)/n
    r=(1-y*y).sqrt()
    ang=i*2.399963229728653
    return torch.stack((r*ang.cos(),y,r*ang.sin()),1)

class FarLayer(nn.Module):
    """Direction-conditioned low-frequency prior represented by a single 3D far layer."""
    def __init__(self,n=6144):
        super().__init__()
        self.n=n
        unit=directions(n)
        self.register_buffer('unit',unit)
        self.register_buffer('kernel',torch.softmax((unit@directions(128).T)*25,dim=1))
        self.desc=nn.Sequential(nn.Conv2d(48,12,1),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(13*3+3+2,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self,fused,radiance,depth,poses,k):
        unit=self.unit
        # Project *directions* to the observed cameras. A direction may have zero visible sources.
        camera=unit[None]@poses[:,:3,:3]
        xyz=camera@k.T
        grid=(xyz[...,:2]/xyz[...,2:].clamp_min(.001)+.5)*k.new_tensor([2/504,2/378])-1
        in_view=(grid.abs().amax(-1)<.995)&(camera[...,2]>.01)
        w=in_view.float()*camera[...,2].clamp_min(0).square()
        features=torch.cat([F.avg_pool2d(radiance,4),self.desc(fused.float())],1)
        rays=F.grid_sample(features,grid[:,:,None],align_corners=False)[:,:,:,0].transpose(1,2)
        denom=w.sum(0)[:,None]
        local=(w[...,None]*rays).sum(0)/denom.clamp_min(1e-5)
        mask=denom.gt(0).float()
        global_mean=features.mean((0,2,3)).expand(self.n,-1)
        # Positive angular smoothing followed by a scene prior for completely unseen directions.
        a=self.kernel
        mass=a@(a.T@mask)
        diffuse=(a@(a.T@(local*mask))+global_mean)/(mass+1)
        context=torch.cat([local,diffuse,global_mean,unit,mask,mass.log1p()],1)
        gray_delta,width=self.predict(context).unbind(1)
        init=.45*diffuse[:,0]+.20*global_mean[:,0]+.35*.44
        gray=(torch.logit(init.clamp(.03,.97))+1.3*gray_delta.tanh()).sigmoid()
        center=poses[:,:3,3].mean(0)
        with torch.no_grad():
            r=4*(depth.amax()+torch.linalg.vector_norm(poses[:,:3,3]-center,dim=1).amax()).clamp_min(.1)
        scale=r*math.sqrt(4*math.pi/self.n)*(.97+.23*width.tanh())
        quat=unit.new_zeros((self.n,4))
        quat[:,0]=1
        return dict(centers=(center+r*unit)[None],scales=scale[None,:,None].expand(1,-1,3),
                    quats=quat[None],gray=gray[None,:,None],opacity=unit.new_full((1,self.n),.94)),mask.mean()

class TransferDecoder(SceneDecoder):
    def __init__(self,arm):
        super().__init__(True)
        self.arm=arm
        self.future,self.calibrate,self.complete,split=ARMS[arm]
        self.bank=AdaptiveBank()
        self.bank.split=bool(split)
        if self.complete:self.far=FarLayer()
        self.bank.detail=arm in ('band','sharp')
        self.bank.sharp=arm=='sharp'
        if self.bank.detail:
            self.bank.gate=nn.Linear(80,8)
            nn.init.zeros_(self.bank.gate.weight)
            nn.init.zeros_(self.bank.gate.bias)
            self.haar=nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,4,3,padding=1),nn.PixelShuffle(2))
            nn.init.zeros_(self.haar[2].bias)
            nn.init.normal_(self.haar[2].weight,std=.001)
    def forward(self,features,voxel,intervals,depth,conf,poses,k):
        v=len(depth)
        if self.calibrate:
            voxel,base,temporal,gain,beta,rms=response(voxel,intervals,depth,poses,k)
        else:
            base,temporal,_,gain=transport(intervals,depth,poses,k,self.graph)
            beta=rms=gain.new_zeros(())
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
        if self.bank.detail:
            z=torch.cat([voxel.sum(1,keepdim=True).asinh(),base,temporal[:,[0,2]].sum(1,keepdim=True),radiance],1)
            a,b,c,d=F.pixel_unshuffle(z,2).reshape(v,4,4,240,320).unbind(2)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                ac=self.haar(.5*torch.cat([a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d],1)).float().tanh()
            radiance=(radiance+.22*(ac-F.interpolate(F.avg_pool2d(ac,4),scale_factor=4))).clamp(.001,.999)
        pred=self.bank(fused,radiance,depth,conf,poses,k)
        observed=gain.new_zeros(())
        if self.complete:
            shell,observed=self.far(fused,radiance,depth,poses,k)
            for key in CLOUD:pred[key]=torch.cat((pred[key],shell[key]),dim=1)
        pred.update(source=radiance[:,0],gain=gain,beta=beta,rms=rms,observed=observed,
                    total=pred['centers'].shape[1])
        assert pred['total']==6*pred['parents']+(self.far.n if self.complete else 0)
        return pred
