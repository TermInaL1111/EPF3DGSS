"""One-level octree subdivision at equal foreground primitive count. Derived from scene_voxels.SurfaceBank."""
import torch
from torch.nn import functional as F
from scene_voxels import SurfaceBank,lift,groups,pool,mat_to_quat,rotmul

@torch.no_grad()
def subdivide(xyz,z,poses,part,color,conf):
    idx,n,width,view,mult,views,nbr,valid=part
    # Subdivision is geometric. It can only create an occupied child with observed support.
    xyz0=xyz-poses[:,:3,3].mean(0)
    fine=(2*xyz0/width[:,None]).floor().long()
    octant=fine[:,0].remainder(2)*4+fine[:,1].remainder(2)*2+fine[:,2].remainder(2)
    occ=torch.bincount(idx*8+octant,minlength=n*8).view(n,8).gt(0).sum(1)
    w=1/mult[:,None].float()
    w=w/pool(w,idx,n)[idx].clamp_min(1e-8)
    origin=pool(w*xyz,idx,n)
    spread=pool(w*((xyz-origin[idx])/width[:,None]).square().sum(-1,keepdim=True),idx,n)
    mu=pool(w*color,idx,n)
    variance=pool(w*(color-mu[idx]).square(),idx,n)
    edge=((mu[nbr,0]-mu).abs()*valid).amax(1)
    reliability=(.5+.5*pool(w*conf,idx,n)[:,0].tanh())*(.7+.3*(views>=2))
    priority=(edge+1.7*variance[:,0].sqrt()+.12*spread[:,0])*reliability
    order=torch.argsort(priority.masked_fill(occ==1,-1),descending=True,stable=True)
    # Allow at most 12.5% new leaves. Avoid spending cuts on empty octants.
    limit=max(0,min(n//8,98304-n))
    cost=occ[order]-1
    choose=(cost.cumsum(0)<=limit)&(cost>0)
    split=torch.zeros(n,dtype=torch.bool,device=z.device)
    split[order]=choose
    extra=int((occ[split]-1).sum())
    if not extra:return part,torch.zeros(n,dtype=torch.bool,device=z.device),0
    donors=torch.zeros_like(split)
    donors[torch.argsort(priority.masked_fill(split,torch.inf),stable=True)[:3*extra]]=True
    assert not (donors&split).any()
    # Distinct level/range keys prevent a child being merged into a different band.
    band=(torch.linalg.vector_norm(xyz0,dim=-1).clamp_min(.25*z.median().clamp_min(1e-4))/z.median().clamp_min(1e-4)).log2().round().long().clamp(-2,3)
    refine=split[idx]
    new_width=width/(1+refine.long())
    cell=torch.where(refine[:,None],fine,torch.div(fine,2,rounding_mode='floor'))
    stride=1<<18
    assert cell.abs().amax()<stride//2-1
    base=cell.new_tensor([stride*stride,stride,1])
    packed=((cell+stride//2)*base).sum(-1)+(2*(band+2)+refine.long())*stride**3
    keys,new_idx=torch.unique(packed,return_inverse=True)
    nn=len(keys)
    assert nn==n+extra
    donor=torch.zeros(nn,dtype=torch.bool,device=z.device)
    donor[new_idx]=donors[idx]  # New keys never mix two parents.
    vi=new_idx*len(poses)+view
    vk,vid,mult=torch.unique(vi,return_inverse=True,return_counts=True)
    views=torch.bincount(vk//len(poses),minlength=nn)
    target=keys[:,None]+torch.cat([base,-base])
    ids=torch.searchsorted(keys,target).clamp_max(nn-1)
    return (new_idx,nn,new_width,view,mult[vid],views,ids,keys[ids]==target),donor,int(split.sum())

class AdaptiveBank(SurfaceBank):
    """Same learned parameters and neighborhood readout as the reference at equal budget."""
    def __init__(self):
        super().__init__()
        self.split=True
        self.detail=self.sharp=False

    def fine_attributes(self,centers,poses,view,idx,w,n,lead,k,rad,hidden,gray,scales):
        # Assign a single reliable support camera per cell before splatting. The result is view independent.
        with torch.no_grad():
            quality=w[:,0].detach()
            best=quality.new_zeros(n).scatter_reduce_(0,idx,quality,'amax')
            order=torch.arange(len(idx),device=idx.device)
            pick=order.new_full((n,),len(idx)).scatter_reduce_(0,idx,order.masked_fill(quality!=best[idx],len(idx)),'amin')
            cam=view[pick]
            r=poses[cam,:3,:3]
            pos=(centers[:,:4]-poses[cam,None,:3,3])@r
            uv=pos@k.T
            uv=(uv[...,:2]/uv[...,2:].clamp_min(1e-5)+.5)*k.new_tensor([1/504,1/378])
            valid=(pos[...,2]>0)&((uv-.5).abs().amax(-1)<.498)
            grid=2*torch.stack((uv[...,0],(uv[...,1]+cam[:,None])/len(rad)),-1)-1
        ac=rad-F.interpolate(F.avg_pool2d(rad,8),rad.shape[-2:],mode='bilinear',align_corners=False)
        smooth=F.avg_pool2d(rad,3,1,1,count_include_pad=False)
        x=F.pad(smooth[...,2:]-smooth[...,:-2],(1,1,0,0))
        y=F.pad(smooth[:,:,2:]-smooth[:,:,:-2],(0,0,1,1))
        atlas=torch.cat((ac,x,y),1).transpose(0,1).reshape(1,3,-1,rad.shape[-1])
        val=F.grid_sample(atlas,grid[None],align_corners=False)[0].permute(1,2,0)*valid[...,None]
        gain,width=self.gate(hidden).split(4,1)
        detail=1.6*gain.sigmoid()*val[...,0].clamp(-.25,.25)
        g=(gray[:,:4]+detail).clamp(.001,.999)
        if self.sharp:
            # Convert the support camera's gradient to the cell basis. Protect the two wide splats.
            with torch.no_grad():
                direction=(val[...,1:]@(r.transpose(1,2)@poses[view[lead],:3,:3])[:,:2,:2]).abs()
                anisotropy=direction/(direction.amax(-1,keepdim=True)+.035)
            factor=1-(.25+.3*width.sigmoid())[...,None]*anisotropy
            scales=torch.cat((scales[:,:4]*F.pad(factor,(0,1),value=1),scales[:,4:]),1)
        return torch.cat((g,gray[:,4:]),1),scales
    def forward(self,feat,radiance,depth,conf,poses,k):
        xyz,z=lift(depth,poses,k)
        idx,n,width,view,mult,views,nbr,valid=groups(xyz,z,poses,self.cap)
        f=feat.permute(0,2,3,1).reshape(-1,48).float()
        color=F.avg_pool2d(radiance,4).reshape(-1,1)
        c=F.interpolate(conf[:,None],(120,160),mode='area').reshape(-1,1).float().clamp(0,100).log1p()
        parent_n=n
        part=(idx,n,width,view,mult,views,nbr,valid)
        if self.split:
            part,donor,nsplit=subdivide(xyz,z,poses,part,color,c)
            idx,n,width,view,mult,views,nbr,valid=part
        else:
            donor=torch.zeros(n,dtype=torch.bool,device=z.device)
            nsplit=0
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
        if self.detail:
            gray,scales=self.fine_attributes(centers,poses,view,idx,w,n,lead,k,radiance,hidden,gray,scales)
        opa=(opacity[...,0]+self.alpha).sigmoid()
        if self.split:
            # Three flat donors drop two opposite fine primitives per additional child.
            keep=~(donor[:,None]&donor.new_tensor([False,True,True,False,False,False]))
            ids=torch.where(keep.reshape(-1))[0]
            assert len(ids)==parent_n*6
            centers,rotations,scales=[x.reshape(-1,x.shape[-1])[ids] for x in (centers,rotations,scales)]
            gray=gray.reshape(-1)[ids]
            opa=opa.reshape(-1)[ids]
        return dict(centers=centers.reshape(1,-1,3),scales=scales.reshape(1,-1,3),
                    quats=rotations.reshape(1,-1,4),opacity=opa.reshape(1,-1),gray=gray.reshape(1,-1,1),
                    parents=parent_n,split=nsplit,voxels=n,observations=len(z),multi=(views>=2).float().mean(),
                    consistency=var.mean(),gaussian_count=parent_n*6)
