"""Matched 504 temporal training. Student inference takes events and K only."""
from train_transfer import *
from indoor_inputs_1216 import CACHE,lz4,source
from train_scene import FILES as BASE_FILES
from scene_counts import COUNTS,loadcount
from tartanair_gaussian_data import pose_matrix
from event_dvlt import load_rgb,voxelize,fit_scene_rays
from distillation import teacher_final_tokens
from temporal_epf import TemporalDecoder,project_grid,sample,interpolate
import os

EXPERIMENT=RUN.parent/'temporal_1220'
NOTE=DOC.parent/'1220_temporal'
ASSETS=Path('/data/userwj/checkpoints/epf')
ARMS=('pooled','ordered')
SHARP=RUN/'formal/sharp/step_020000.pt'
SOURCES=BASE_FILES+FILES+['distillation.py','temporal_epf.py','scripts/temporal_train.py','scripts/temporal_run.sh',
                          'tartanair_data.py','tartanair_gaussian_data.py','scripts/replica_shared_1215.py']

def packet(s,j,counts):
    if str(j) in counts:
        return np.frombuffer(lz4.frame.decompress((CACHE/s/f'v{j}').read_bytes()),np.float32).reshape(5,480,640)
    # Below the original 1000-event cache threshold. Read the same causal 20 ms directly.
    seq=source(s)
    try:
        end=j*100000000
        lo,hi=seq._lower_bound(end-20000000),seq._lower_bound(end)
        assert 0<=hi-lo<1000
        seq.ends[j]=(lo,hi)
        return voxelize(seq.packet(j)).numpy()
    finally:seq.close()

class StreamViews(Views):
    def __init__(self,rows,train):
        super().__init__(rows)
        self.train=train
    def __getitem__(self,index):
        v,ct,y,future,gt,ns,events=super().__getitem__(index)
        s,i,(l,t,w,h),_,seed=self.items[index]
        counts=read(CACHE/s/'counts.json')
        extra=np.stack([packet(s,j,counts) for j in range(i+1,i+15,2)])
        track=np.stack([pose_matrix(r) for r in self.tracks[s][i:i+15]])
        track=np.linalg.solve(track[:1],track)
        base=[torch.cat([v,torch.from_numpy(extra)]),ct,y,future,gt,ns,events]
        if not self.train:return base,track,None,None
        env,seq=s.split('/')
        folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/env/'Data_easy'/seq/'image_lcam_front'
        def rgb(j):
            x=cv2.imread(str(folder/f'{j:06}_lcam_front.png'))
            x=cv2.resize(x,(640,480),interpolation=cv2.INTER_AREA)[t:t+h,l:l+w]
            return cv2.resize(x,(504,378),interpolation=cv2.INTER_AREA)[:,:,::-1]
        teacher=np.stack([rgb(j) for j in range(i,i+15,2)])
        def signed(j):
            neg,pos=loadcount(COUNTS/s/str(j)).astype(np.float32)
            u=cv2.resize(pos-neg,(640,480),interpolation=cv2.INTER_AREA)
            return cv2.resize(u[t:t+h,l:l+w],(160,120),interpolation=cv2.INTER_AREA)
        j=i+2*(seed%7)+1
        return base,track,teacher,np.stack([signed(j),signed(j+1)])

def unpack(batch,item):
    base,track,rgb,event=batch
    v,ct,k,y=prepare(base,item)
    y['track']=track.float().cuda(non_blocking=True)
    if rgb is not None:
        y.update(rgb=rgb.cuda(non_blocking=True).permute(0,3,1,2).float()[None]/255,
                 event=event.cuda(non_blocking=True),index=item[-1]%7)
    return v[:8].contiguous(),v[8:].contiguous(),ct,k,y

def setup(arm):
    net,old,check,config=init_all(['sharp'])
    parent=digest(SHARP)
    assert parent==read(DOC/'selection.json')['results']['sharp']['checkpoint']
    torch.manual_seed(221)
    model=TemporalDecoder(torch.load(SHARP,map_location='cpu',weights_only=True)['decoder'],arm=='ordered')
    cfg=dict(arm=arm,seed=221,steps=STEPS,geometry=config['sharp']['geometry'],sharp=parent,
             plan=digest(PLAN),teacher=digest(ASSETS/'dvlt.safetensors'),
             code={s:digest(ROOT/s) for s in SOURCES},params=sum(t.numel() for t in model.parameters()),
             initial=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.parameters())).hexdigest())
    return net,model.cuda(),check,cfg

@torch.no_grad()
def teacher_targets(teacher,rgb):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tokens=teacher_final_tokens(teacher,rgb,16)
        pos=teacher._get_rope_positions(8,378,504,rgb.device)
        raw=teacher._decode(tokens,378,504,1,8,pos)
    p=fit_scene_rays(raw,378,504,deterministic=True)[0][0].float()
    return raw['depth'][0,...,0].float(),raw['depth_conf'][0].float(),p

def geometry_loss(pred,geo,teacher,k):
    d,c,p=teacher
    depth,poses=pred['depth'],pred['poses']
    ratio=geo[1].median().clamp_min(.001)/d.median().clamp_min(.001)
    weight=(c.clamp(0,100).log1p()+.05)
    err=(depth.clamp_min(.001).log()-(ratio*d).clamp_min(.001).log()).abs()
    ld=(err.clamp_max(1)*weight).mean()/weight.mean()
    a=torch.arange(7,device=k.device)
    i,j=torch.cat([a,a+1]),torch.cat([a+1,a])
    g,z=project_grid(d[i],p[i],p[j],k,(54,72))
    valid=(z>0)&(g.abs().amax(-1)<.98)&((sample(d[j,None],g)[:,0]-z).abs()<.08*z)
    est,_=project_grid(depth[i],poses[i],poses[j],k,(54,72))
    diff=(est-g).abs().clamp_max(.30).mean(-1)
    return ld,(diff*valid).sum()/valid.sum().clamp_min(1)

def motion_loss(pred,geo,y):
    gt=y['track']
    def length(p):return p[:,:3,3].diff(dim=0).norm(dim=-1).sum()
    scale=length(geo[-1])/length(gt[::2]).clamp_min(.0001)
    ref=gt.clone()
    ref[:,:3,3]*=scale
    unit=geo[1].median().clamp_min(.001)
    truth=torch.linalg.solve(queries(dict(fitted_c2w=ref[None,::2],metric_scale=1.)),ref[1::2])
    from temporal_epf import se3
    def err(a,b):
        return (a[:,:3,:3]-b[:,:3,:3]).abs().mean()+(a[:,:3,3]-b[:,:3,3]).abs().mean()/unit
    return err(pred['poses'],ref[::2])+err(pred['mid'],ref[1::2])+2*err(se3(pred['twist']),truth)

def event_loss(pred,y):
    j=y['index']
    q=torch.stack([pred['poses'][j],pred['mid'][j],pred['poses'][j+1]])
    k=y['ks'].clone()
    k[:2]/=4
    attrs=[pred[key][0].float().contiguous() for key in CLOUD]
    img,alpha,_=rasterization(*attrs,q.inverse(),k.expand(3,3,3).contiguous(),160,120,packed=False,eps2d=.25)
    x=img[...,0].clamp_min(.035).log().diff(dim=0)
    valid=alpha.detach()[...,0].gt(.8)
    mask=valid[:-1]&valid[1:]
    def norm(t):
        z=t*mask
        return z/(z.square().mean((-2,-1),keepdim=True)+1e-5).sqrt()
    return (norm(x)-norm(y['event'])).abs().clamp_max(3).mean()

def forward(m,geo,v,extra,ct,k,y,lp,mode,teacher=None):
    pred=m(geo,v,extra,ct,k)
    q=pred['mid']
    K=y['ks'].expand(7,3,3)
    gt=y['interior']
    if mode!='native':
        fq=label_queries(pred['poses'],y)
        fk=y['kq'].expand(3,3,3)
        if mode=='future':q,K,gt=fq,fk,y['future']
        else:q,K,gt=[torch.cat([a[::2],b]) for a,b in zip([q,K,gt],[fq,fk,y['future']])]
    image,alpha,fg=project(pred,q,K)
    psnr,ssim=gray_metrics(image,gt)
    motion=motion_loss(pred,geo,y)
    row=dict(direct=float(psnr.detach().mean()),ssim=float(ssim.detach().mean()),total=pred['total'],
             motion=float(motion.detach()),foreground=float(fg.detach().mean()))
    if mode!='train':
        row.update(assess(image,gt))
        return None,row
    src=pred['source']-y['src']
    gray=src.abs().mean()+.25*(src.diff(dim=-1).abs().mean()+src.diff(dim=-2).abs().mean())
    coverage=-fg[:4].clamp(1e-5,1).log().mean()
    reduced=F.interpolate(torch.stack((image,gt),1),size=(192,256),mode='area')
    vgg=lp.vgg_loss(*reduced.unbind(1))
    band=multiscale(image,gt)+.35*multiscale(pred['source'],y['src'])
    nvs=.8*(image-gt).abs().mean()+.2*(1-ssim.mean())+(image-gt).square().mean()+.1*vgg
    ld,correspondence=geometry_loss(pred,geo,teacher,k)
    event=event_loss(pred,y)
    loss=nvs+.02*coverage+.5*gray+1.25*band+.16*ld+1.2*correspondence+1.5*motion+.045*event
    row.update({key:float(z.detach()) for key,z in dict(loss=loss,nvs=nvs,depth=ld,transfer=correspondence,
                                                         gray=gray,event=event,band=band).items()})
    return loss,row

def main(gpu,test):
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.90)
    plan=read(PLAN)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    base=[v for k,v in m.named_parameters() if not k.startswith('motion.')]
    optimizer=torch.optim.AdamW([dict(params=base),dict(params=m.motion.parameters())])
    folder=EXPERIMENT/('test' if test else 'formal')/arm
    folder.mkdir(parents=True,exist_ok=True)
    meta=folder/'config.json'
    if meta.exists() and not test:assert read(meta)==cfg
    else:write(meta,cfg)
    start=max((int(p.stem[5:]) for p in folder.glob('step_*.pt')),default=0) if not test else 0
    if start:
        st=torch.load(folder/f'step_{start:06}.pt',map_location='cpu',weights_only=True)
        assert st['step']==start and cfg==st['config']
        m.load_state_dict(st['decoder'])
        optimizer.load_state_dict(st['optimizer'])
    print(arm,cfg['params'],cfg['initial'],'start',start)
    lp=PerceptualMetrics('cuda')
    teacher=load_rgb(ASSETS)
    def batches(rows,train):
        loader=DataLoader(StreamViews(rows,train),batch_size=None,pin_memory=True,num_workers=3 if train else 2)
        for item,batch in zip(rows,loader,strict=True):
            v,extra,ct,k,y=unpack(batch,item)
            geo=frozen_geometry(net,v)
            yield item,(geo,v,extra,ct,k,y,lp)
    @torch.no_grad()
    def validate(i):
        m.eval()
        for mode in ('native','future'):
            dest=folder/f'{mode}_{i:06}.json'
            if not test and dest.exists():continue
            val=[]
            for item,data in batches(plan[mode][:1 if test else 48],False):
                _,row=forward(m,*data,mode)
                val.append(dict(seq=item[0],frame=item[1],**row))
            avg={k:float(np.mean([r[k] for r in val])) for k in row}
            write(dest,dict(step=i,avg=avg,rows=val))
            print('val',mode,i,{k:round(v,5) for k,v in avg.items()})
        m.train()
    def save(i):
        check()
        dest=folder/f'step_{i:06}.pt'
        torch.save(dict(config=cfg,step=i,decoder=m.state_dict(),optimizer=optimizer.state_dict()),dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
    if start%4000==0:validate(start)
    rows=plan['train'][start:3 if test else STEPS]
    with (folder/f'train_{start:06}_{time.time_ns()}.jsonl').open('x',buffering=1) as log:
        stamp=time.monotonic()
        for i,(item,data) in enumerate(batches(rows,True),start+1):
            lr=(.10+.45*(1+math.cos(math.pi*(i-1)/(STEPS-1))))*min(1.,i/300+.05)
            for group,peak in zip(optimizer.param_groups,[2.e-5,2.e-4]):group['lr']=lr*peak
            optimizer.zero_grad(set_to_none=True)
            y=data[5]
            target=teacher_targets(teacher,y['rgb'])
            loss,row=forward(m,*data,'train',target)
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
            if i<=2:
                assert norm>0 and all(p.grad is None for p in net.parameters())
                for branch in [m.motion.te.qkv,m.motion.te.texture,m.motion.anchor,m.motion.depth,
                               m.motion.interval,m.motion.radiance,m.motion.feature,m.bank.shape,m.bank.color]:
                    assert any(t.grad is not None and t.grad.abs().max()>0 for t in branch.parameters()),branch
            optimizer.step()
            row.update(step=i,seq=item[0],frame=item[1],seed=item[-1],lr=lr,norm=norm,
                       events=y['events'],counts=y['ns'],seconds=time.monotonic()-stamp)
            log.write(json.dumps(row,allow_nan=False)+'\n')
            if i<=3 or i%100==0:print('step',i,row,'MiB',int(torch.cuda.max_memory_allocated()/2**20))
            del loss,target
            if i%1000==0 or (test and i==3):save(i)
            if i%4000==0:validate(i)
            stamp=time.monotonic()
    check()
    print(arm,'done')
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2]=='test')
