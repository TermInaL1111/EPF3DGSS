"""TartanAir 504x378, frozen G0, a single 8-view map for seven queries."""
import sys,os,time,hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from gsplat import rasterization
from indoor_inputs_1216 import CACHE,OUT,plan,lz4,source
from tartanair_gaussian_data import MODEL_K,NATIVE_K,resize_intrinsics
from event_dvlt import EventDVLT,voxelize
from image_metrics import gray_metrics,PerceptualMetrics
from scripts.replica_shared_1215 import pp
from scripts.geometry_dev_1216 import INDOOR,digest,write,read
HEADS={'fixed':'ray_joint','feedback':'ray_joint_feedback','fusion':'ray_warp','anchor':'ray_expand'}
RUN=INDOOR.parent/'heads_1216'
GEOM=INDOOR/'step_012000.pt'
SCHED=OUT/'schedule.json'
CODE=[Path(__file__),Path('scripts/indoor_inputs_1216.py'),*[Path(k+'.py') for k in
      ('indoor_heads','event_voxel_feedback','event_dvlt','ray_gaussians','tartanair_data','image_metrics')]]
class Clips:
    def __init__(self,rows):
        self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,j):
        seq,i=self.rows[j]
        path=CACHE/seq
        src=range(i,i+15,2)
        if not (path/'counts.json').exists():
            import cv2
            s=source(seq)
            try:
                v=torch.stack([voxelize(s.packet(t)) for t in src])
                y=np.stack([cv2.cvtColor(s.rgb(t),cv2.COLOR_RGB2GRAY) for t in range(i,i+15)])
                return v,torch.from_numpy(y),[s.ends[t][1]-s.ends[t][0] for t in src]
            finally:s.close()
        counts=read(path/'counts.json')
        def load(f,dtype):return np.frombuffer(lz4.frame.decompress(f.read_bytes()),dtype)
        x=np.stack([load(path/f'v{t}',np.float32) for t in src]).reshape(8,5,480,640)
        y=np.stack([load(path/f'g{t}',np.uint8) for t in range(i,i+15)]).reshape(15,480,640)
        return torch.from_numpy(x),torch.from_numpy(y),[counts[str(t)] for t in src]

def setup(arm):
    torch.manual_seed(11)
    geometry=digest(GEOM)
    assert geometry=='e3454c0b935255f49a2700e54c797f53054872b84d202dcbda601ef128450b9b'
    model=EventDVLT(Path('/data/userwj/checkpoints/epf')).cuda().eval()
    g=torch.load(GEOM,map_location='cpu',weights_only=True)
    assert g['step']==12000 and not g['config']['f3'] and g['config']['image_size']==504
    model.configure_head(HEADS[arm])
    model.fixed_ray_seed=True
    keys={n for n,p in model.named_parameters() if p.requires_grad and not n.startswith('event_adapter.')}
    assert not model.load_state_dict(g['model'],strict=False).unexpected_keys
    params={}
    for n,p in model.named_parameters():
        p.requires_grad_(n.startswith(('geometry_features.','field_features.','gs_head.')))
        if p.requires_grad:params[n]=p
    assert keys==set(g['model'])|set(params)|{'log_metric_scale'}
    def frozen():
        cur=model.state_dict()
        assert all(torch.equal(cur[n].cpu(),v) for n,v in g['model'].items())
    initial={n:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for n,v in params.items()}
    cfg=dict(arm=arm,seed=11,head=HEADS[arm],geometry_sha=geometry,initial=initial,schedule=digest(SCHED),
             code={p.name:digest(p) for p in CODE},budget=12000,lr=.0001,parameters=sum(p.numel() for p in params.values()))
    return model,params,keys,cfg,frozen

@torch.no_grad()
def queries(pred):
    p=pred['fitted_c2w'][0].float()
    p=torch.linalg.solve(p[:1],p)
    p[:,:3,3]*=pred['metric_scale']
    log=pp.from_matrix(p,ltype=pp.SE3_type,atol=1e-4,rtol=1e-4).Log().tensor()
    return pp.se3(.5*(log[:-1]+log[1:])).Exp().matrix()

def step(model,batch,lp):
    v,y,counts=batch
    assert min(counts)>=1000
    v=v[None].cuda(non_blocking=True)
    k=torch.as_tensor(resize_intrinsics(NATIVE_K,(640,640),(504,378)),device='cuda',dtype=torch.float32)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=model(v,v.new_zeros(1,8,32,96,128),steps=16,source_cameras=(k.expand(1,8,3,3),None),
                   return_geometry=True,return_source_raster=True,image_size=(378,504))
    assert pred['centers'].shape==(1,768000,3)
    query=queries(pred)
    kr=torch.as_tensor(MODEL_K,device='cuda',dtype=torch.float32).clone()
    kr[:2,2]+=.5
    attrs=[pred[key][0].float().contiguous() for key in ('centers','quats','scales','opacity','gray')]
    image,alpha,_=rasterization(*attrs,torch.linalg.inv(query),kr.expand(7,3,3).contiguous(),640,480,packed=False,eps2d=.25)
    image=image[...,0]
    y=y.cuda(non_blocking=True).float()/255
    target=y[1::2]
    diff=image-target
    psnr,ssim=gray_metrics(image,target)
    residual=pred['source_raster_color'][0]-y[::2]
    src=residual.abs().mean()+.25*(residual.diff(dim=-1).abs().mean()+residual.diff(dim=-2).abs().mean())
    coverage=-alpha.float().clamp(1e-5,1).log().mean()
    l1=diff.abs().mean()
    mse=diff.square().mean()
    reduced=F.interpolate(torch.stack((image,target),1),size=(192,256),mode='area')
    vgg=lp.vgg_loss(*reduced.unbind(1))
    loss=.8*l1+.2*(1-ssim.mean())+mse+.1*vgg+.02*coverage+.5*src
    info=dict(loss=loss,psnr=psnr.mean(),ssim=ssim.mean(),source=src,coverage=coverage,vgg192=vgg,l1=l1,mse=mse)
    return loss,dict(counts=counts,**{k:float(t.detach()) for k,t in info.items()})

def main(arm,smoke=False):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.62)
    schedule=read(SCHED)
    assert json.loads(json.dumps(plan()))==schedule
    out=RUN/('test' if smoke else 'formal')/arm
    out.mkdir(exist_ok=True,parents=True)
    model,params,keys,cfg,frozen=setup(arm)
    initial=out/'config.json'
    if initial.exists():assert read(initial)==cfg
    else:write(initial,cfg)
    optimizer=torch.optim.AdamW(params.values(),lr=cfg['lr'])
    snapshots=sorted(out.glob('step_*.pt'))
    start=0
    if snapshots and not smoke:
        state=torch.load(snapshots[-1],map_location='cpu',weights_only=True)
        assert state['config']==cfg and set(state['model'])==keys
        model.load_state_dict(state['model'],strict=False)
        optimizer.load_state_dict(state['optimizer'])
        start=state['step']
        frozen()
    lp=PerceptualMetrics('cuda')
    def save(i):
        frozen()
        path=out/f'step_{i:06}.pt'
        state=dict(model={n:v.detach().cpu() for n,v in model.state_dict().items() if n in keys},
                   optimizer=optimizer.state_dict(),step=i,config=cfg,image_size=504,head=HEADS[arm],
                   geometry='predicted',f3=False)
        torch.save(state,path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    @torch.no_grad()
    def validate(i):
        result=out/f'val_{i:06}.json'
        if result.exists() and not smoke:return
        rows=[]
        for item,batch in zip(dev,devloader,strict=True):
            _,row=step(model,batch,lp)
            rows.append(dict(seq=item[0],frame=item[1],**row))
        avg={k:np.mean([r[k] for r in rows]) for k in ('psnr','ssim','vgg192','loss')}
        write(result,dict(step=i,avg=avg,rows=rows))
        print(arm,'validation',i,avg,flush=True)
    dev=schedule['val'][:1] if smoke else schedule['val']
    devloader=DataLoader(Clips(dev),batch_size=None,num_workers=0 if smoke else 2,pin_memory=True)
    if start in (0,1000,2000,4000,8000,12000):validate(start)
    rows=schedule['train'][start:2 if smoke else 12000]
    loader=DataLoader(Clips(rows),batch_size=None,num_workers=0 if smoke else 3,pin_memory=True)
    stamp=time.monotonic()
    with (out/f'train_{start:06}_{time.time_ns()}.jsonl').open('x',buffering=1) as log:
        for i,(item,batch) in enumerate(zip(rows,loader,strict=True),start+1):
            optimizer.zero_grad(set_to_none=True)
            loss,row=step(model,batch,lp)
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
            if i<=2:
                assert norm>0
                groups={n.split('.')[1] for n,p in params.items() if n.startswith('gs_head.') and p.grad is not None and p.grad.abs().max()>0}
                assert dict(fixed='radiance',feedback='coarse_feedback',anchor='expand',fusion='fusion')[arm] in groups
                print('gradients',sorted(groups))
            optimizer.step()
            now=time.monotonic()
            record=dict(step=i,seq=item[0],frame=item[1],norm=norm,seconds=now-stamp,peak_mib=torch.cuda.max_memory_allocated()/2**20,**row)
            log.write(json.dumps(record,allow_nan=False)+'\n')
            if i<=2 or i%100==0:print(arm,record,flush=True)
            if i%1000==0 or (smoke and i==2):save(i)
            if i in (1000,2000,4000,8000,12000):validate(i)
            stamp=now
    frozen()
    print(arm,'completed',flush=True)
if __name__=='__main__':
    for arm in sys.argv[1:]:
        if arm!='test':main(arm,'test' in sys.argv)
        torch.cuda.empty_cache()
