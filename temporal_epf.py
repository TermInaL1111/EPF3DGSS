"""Ordered event patches, SE(3) interval corrections and feature transport into a 3D voxel map."""
import torch
from torch import nn
from torch.nn import functional as F
from scene_voxels import block
from transfer_voxels import TransferDecoder, response, CLOUD
from scripts.replica_shared_1215 import pp


def resize(x, size):
    return F.interpolate(x, size, mode='bilinear', align_corners=False)


def project_grid(d, src, dst, k, size=(30,40)):
    """Transform depth-camera pixel centers to the destination sampling grid."""
    h,w=size
    y,x=torch.meshgrid(torch.arange(h,device=k.device),torch.arange(w,device=k.device),indexing='ij')
    pix=torch.stack(((x+.5)*504/w-.5,(y+.5)*378/h-.5,torch.ones_like(x)),-1).reshape(-1,3)
    rays=pix@k.inverse().T
    z=resize(d[:,None],size).flatten(2).transpose(1,2)
    cam=(z*rays)@src[:,:3,:3].transpose(1,2)+(src[:,:3,3]-dst[:,:3,3])[:,None]
    uv=cam@dst[:,:3,:3]@k.T
    depth=uv[...,2:].clamp_min(1.e-5)
    grid=(uv[...,:2]/depth+.5)*k.new_tensor([2/504,2/378])-1
    return grid.reshape(-1,h,w,2),uv[...,2].reshape(-1,h,w)


def sample(x,g):
    return F.grid_sample(x,g,align_corners=False)


def se3(x):
    return pp.se3(x).Exp().matrix()


def interpolate(p,delta,t=.5):
    """Original log-coordinate interpolation plus an endpoint-preserving local twist."""
    log=pp.from_matrix(p,ltype=pp.SE3_type,atol=1e-4,rtol=1e-4).Log().tensor()
    return se3((1-t)*log[:-1]+t*log[1:])@se3((4*t*(1-t))*delta)


def small(layer):
    nn.init.normal_(layer.weight,std=.001)
    nn.init.zeros_(layer.bias)
    return layer


class TemporalPatches(nn.Module):
    def __init__(self,ordered):
        super().__init__()
        self.ordered=ordered
        self.stem=nn.Sequential(block(2,16,2),block(16,32,2))
        self.time=nn.Parameter(torch.randn(1,5,32,1,1)*.1)
        self.qkv=nn.Conv2d(32,96,1)
        self.global_time=nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,16))
        self.merge=block(80,32)
        self.texture=nn.Sequential(block(10,16),block(16,16))

    def forward(self,v):
        n=len(v)
        # Each polarity has a separate plane in each bin. No time mixing before the shared stem.
        x=F.avg_pool2d(torch.stack([v.clamp_min(0),(-v).clamp_min(0)],2).flatten(0,1),4)
        x=(x/(x.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.025))).asinh()
        x=x.reshape(n,5,2,120,160)
        if not self.ordered:
            x=x.mean(1,keepdim=True).expand_as(x)
        fine=self.texture(x.flatten(1,2))
        u=self.stem(x.flatten(0,1)).reshape(n,5,32,30,40)
        q,k,val=self.qkv((u+self.time).flatten(0,1)).reshape(n,5,3,4,8,30,40).unbind(2)
        a=((q[:,2:3]*k).sum(3)*8**-.5).softmax(1)
        local=(val*a.unsqueeze(3)).sum(1).flatten(1,2)
        seq=self.global_time(u.mean((-2,-1)).flatten(1))[:,:,None,None].expand(-1,-1,30,40)
        return self.merge(torch.cat([u.mean(1),local,seq],1)),fine


def motion_head(channels):
    return nn.Sequential(block(channels,48),block(48,32,2),block(32,16,2),
                         nn.AdaptiveAvgPool2d((3,4)),nn.Flatten(),nn.Linear(192,96),
                         nn.SiLU(),small(nn.Linear(96,6)))


class MotionFusion(nn.Module):
    def __init__(self,ordered):
        super().__init__()
        self.te=TemporalPatches(ordered)
        self.context=nn.Sequential(block(96+32+2,64),block(64,32))
        self.depth=nn.Sequential(block(32,32),small(nn.Conv2d(32,1,3,padding=1)))
        self.anchor=motion_head(64)
        self.interval=motion_head(32*3+4)
        self.align=nn.Sequential(block(32+16*3+2,48),block(48,32))
        self.radiance=nn.Sequential(small(nn.Conv2d(32,16,3,padding=1)),nn.PixelShuffle(4))
        self.feature=small(nn.Conv2d(32,48,1))

    def forward(self,v,extra,d,c,p,k,prior,ablation):
        n=len(v)
        packets=torch.cat([v,extra])
        if ablation=='reverse':packets=packets.flip(1)
        local,fine=self.te(packets)
        aux=resize(torch.stack([d.clamp_min(.001).log(),c.clamp(0,100).log1p()],1),(30,40))
        ctx=self.context(torch.cat([resize(prior.float(),(30,40)),local[:n],aux],1))
        bias=resize(self.depth(ctx),d.shape[-2:])[:,0]
        dep=d*(.30*bias.tanh()).exp()
        unit=d.detach().median().clamp_min(.001)
        scale=torch.cat([.025*unit.expand(3),unit.new_full((3,),.035)])
        a=self.anchor(torch.cat([ctx,ctx-ctx.mean(0)],1)).tanh()*scale
        anchors=p@se3(a)
        anchors=torch.linalg.solve(anchors[:1],anchors)
        if ablation=='fixed':dep,anchors=d,p
        base=interpolate(anchors,torch.zeros_like(a[:-1]))
        # Mid-packet matching against both endpoints at the initial trajectory.
        evidence=[local[n:]]
        for sl in (slice(None,-1),slice(1,None)):
            grid,z=project_grid(dep[sl],anchors[sl],base,k)
            good=((grid.abs().amax(-1)<1)&(z>0))[:,None]
            warped=sample(local[n:],grid)*good
            corr=F.cosine_similarity(warped,local[:n][sl],dim=1)
            evidence.extend([ctx[sl]-warped,corr[:,None],good.float()])
        delta=self.interval(torch.cat(evidence,1)).tanh()*scale*2
        if ablation=='linear':delta=torch.zeros_like(delta)
        mid=base@se3(delta)
        aligned=[resize(ctx,(120,160)),fine[:n]]
        for sl,pad in ((slice(None,-1),(0,1)),(slice(1,None),(1,0))):
            grid,z=project_grid(dep[sl],anchors[sl],mid,k,(120,160))
            if ablation=='identity':
                grid,_=project_grid(dep[sl],anchors[sl],anchors[sl],k,(120,160))
            valid=(grid.abs().amax(-1)<1)&(z>0)
            # Reproject to the opposite source to reject occluded correspondences.
            other=slice(1,None) if sl.start is None else slice(None,-1)
            with torch.no_grad():
                g,zd=project_grid(dep[sl],anchors[sl],anchors[other],k,(120,160))
                expected=sample(dep[other,None],g)[:,0]
                valid=valid&(zd>0)&((zd-expected).abs()<.12*zd)
            w=valid[:,None].float()
            aligned.append(F.pad(torch.cat([w*sample(fine[n:],grid),w],1),(0,0,0,0,0,0,*pad)))
        joint=self.align(torch.cat(aligned,1))
        return dict(depth=dep,poses=anchors,mid=mid,twist=delta,
                    residual=.55*self.radiance(joint).tanh(),update=.35*self.feature(joint).tanh())


class TemporalDecoder(TransferDecoder):
    def __init__(self,weights,ordered):
        super().__init__('sharp')
        self.load_state_dict(weights,strict=True)
        self.motion=MotionFusion(ordered)

    def forward(self,geo,voxel,extra,intervals,k,ablation='full'):
        features,depth,conf,poses=geo
        v=len(depth)
        assert len(extra)==len(intervals)==v-1
        with torch.autocast('cuda',dtype=torch.bfloat16):
            taps=torch.cat([layer(x) for layer,x in zip(self.tap,features,strict=True)],-1)
            mean=taps.float().mean(1)
            stats=torch.cat([mean.mean(0),mean.std(0,unbiased=False)])
            offset,contrast=self.scene(stats).float().unbind()
            prior=taps.transpose(1,2).reshape(v,96,27,36)
        state=self.motion(voxel,extra,depth,conf,poses,k,prior,ablation)
        depth,poses=state['depth'],state['poses']
        voxel,base,temporal,gain,beta,rms=response(voxel,intervals,depth,poses,k)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            event=self.encoder(torch.cat((voxel.asinh(),base,temporal),1))
            aux=F.interpolate(torch.stack((depth.clamp_min(.001).log(),conf.clamp(0,100).log1p()),1),(27,36),mode='area')
            context=resize(self.geometry(torch.cat((prior,aux),1)),(120,160))
            fused=self.fuse(torch.cat((context,event),1))
            update=state.pop('update')
            residual=state.pop('residual')
            if ablation!='no_fusion':fused=fused+update.to(fused.dtype)
            detail=self.readout(fused).float()
        logits=1.9*base*(1+.5*contrast.tanh())-.34+.8*offset.tanh()+1.4*detail.tanh()
        radiance=torch.sigmoid(logits if ablation=='no_fusion' else logits+residual)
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
        pred.update(state)
        return pred
