"""Dual-arm event stream to 3D voxel Gaussian experiment. No test-time optimization."""
from pathlib import Path
import time,sys,json,hashlib,os,math
import torch,numpy as np
from torch.nn import functional as F
from torch.utils.data import DataLoader
from gsplat import rasterization
from indoor_train_1216 import GEOM,INDOOR,queries,MODEL_K,NATIVE_K,resize_intrinsics,EventDVLT,gray_metrics,PerceptualMetrics,digest,write,read
from scene_data import SceneClips
from scene_counts import NOTES,ROOT,COUNTS
from scene_voxels import SceneDecoder,frozen_geometry
RUN=INDOOR.parent/'scene_1217'
SCHEDULE=NOTES/'schedule.json'
FILES=['event_transport.py','scene_voxels.py','event_dvlt.py','image_metrics.py','scripts/indoor_train_1216.py',
       'scripts/indoor_inputs_1216.py','scripts/scene_counts.py','scripts/scene_data.py','scripts/train_scene.py']
NODES=(0,1000,2000,4000,8000,12000,16000,20000)

def init(arm):
    assert arm in ['integral','graph']
    torch.manual_seed(11)
    net=EventDVLT(Path('/data/userwj/checkpoints/epf')).cuda().eval()
    g=torch.load(GEOM,map_location='cpu',weights_only=True)
    expect={n for n,p in net.named_parameters() if p.requires_grad and not n.startswith(
        ('gs_head.','event_adapter.','geometry_features.','field_features.')) and n!='log_metric_scale'}
    assert set(g['model'])==expect and g['step']==12000 and g['config']['image_size']==504
    assert not net.load_state_dict(g['model'],strict=False).unexpected_keys
    net.requires_grad_(False)
    net.eval()
    dec=SceneDecoder(graph=arm=='graph').cuda()
    def frozen():
        cur=net.state_dict()
        assert all(torch.equal(v,cur[k].cpu()) for k,v in g['model'].items())
    cfg=dict(geometry=digest(GEOM),arm=arm,seed=11,steps=20000,max_voxels=dec.bank.cap,schedule=digest(SCHEDULE),
             code={s:digest(ROOT/s) for s in FILES},params=sum(x.numel() for x in dec.parameters()),
             initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in dec.parameters())).hexdigest())
    assert cfg['geometry']=='e3454c0b935255f49a2700e54c797f53054872b84d202dcbda601ef128450b9b'
    return net,dec,frozen,cfg

def decode(net,dec,v,ct,k):
    features,depth,conf,poses=frozen_geometry(net,v)
    result=dec(features,v,ct,depth,conf,poses,k)
    assert 0<result['voxels']<=dec.bank.cap and result['centers'].shape==(1,6*result['voxels'],3)
    return result,poses

def step(net,dec,batch,lp):
    v,y,ns,ct=batch
    v=v.cuda(non_blocking=True)
    ct=ct.cuda(non_blocking=True)
    k=torch.as_tensor(resize_intrinsics(NATIVE_K,(640,640),(504,378)),device='cuda',dtype=torch.float32)
    pred,poses=decode(net,dec,v,ct,k)
    query=queries(dict(fitted_c2w=poses[None],metric_scale=1.))
    kr=torch.as_tensor(MODEL_K,device='cuda',dtype=torch.float32).clone()
    kr[:2,2]+=.5
    attrs=[pred[key][0].float().contiguous() for key in ('centers','quats','scales','opacity','gray')]
    image,alpha,_=rasterization(*attrs,torch.linalg.inv(query),kr.expand(7,3,3).contiguous(),640,480,packed=False,eps2d=.25)
    image=image[...,0]
    y=y.cuda(non_blocking=True).float()/255
    target=y[1::2]
    diff=image-target
    psnr,ssim=gray_metrics(image,target)
    residual=pred['source']-y[::2]
    src=residual.abs().mean()+.25*(residual.diff(dim=-1).abs().mean()+residual.diff(dim=-2).abs().mean())
    coverage=-alpha.float().clamp(1e-5,1).log().mean()
    l1=diff.abs().mean()
    mse=diff.square().mean()
    reduced=F.interpolate(torch.stack((image,target),1),size=(192,256),mode='area')
    vgg=lp.vgg_loss(*reduced.unbind(1))
    loss=.8*l1+.2*(1-ssim.mean())+mse+.1*vgg+.02*coverage+.5*src
    info=dict(loss=loss,psnr=psnr.mean(),ssim=ssim.mean(),source=src,coverage=coverage,vgg192=vgg,l1=l1,mse=mse,
              support=pred['multi'],var=pred['consistency'],gain=pred['gain'],alpha=alpha.mean(),sum_ct=ct.double().sum(),
              source_psnr=(-10*residual.square().mean((1,2)).clamp_min(1e-10).log10()).mean())
    return loss,dict(counts=ns,voxels=pred['voxels'],observations=pred['observations'],gaussians=pred['gaussian_count'],
                     **{k:float(t.detach()) for k,t in info.items()})

def main(arm,test):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.34)
    schedule=read(SCHEDULE)
    assert len(schedule['train'])==20000 and len(schedule['val'])==48
    if not test:
        assert len(read(NOTES/'counts.json'))==101
    out=RUN/('test' if test else 'formal')/arm
    out.mkdir(parents=True,exist_ok=True)
    net,dec,frozen,cfg=init(arm)
    config=out/'config.json'
    if config.exists() and not test:assert read(config)==cfg
    else:write(config,cfg)
    optimizer=torch.optim.AdamW(dec.parameters(),lr=1e-4)
    start=0
    snaps=sorted(out.glob('step_*.pt'))
    if snaps and not test:
        st=torch.load(snaps[-1],map_location='cpu',weights_only=True)
        assert st['config']==cfg
        start=st['step']
        dec.load_state_dict(st['decoder'],strict=True)
        optimizer.load_state_dict(st['optimizer'])
    lp=PerceptualMetrics('cuda')
    def save(i):
        frozen()
        dest=out/f'step_{i:06}.pt'
        torch.save(dict(config=cfg,step=i,decoder=dec.state_dict(),optimizer=optimizer.state_dict()),dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
    dev=schedule['val'][:1] if test else schedule['val']
    @torch.no_grad()
    def validate(i):
        dest=out/f'val_{i:06}.json'
        if dest.exists() and not test:return
        dec.eval()
        rows=[]
        for item,batch in zip(dev,DataLoader(SceneClips(dev),batch_size=None,pin_memory=True,num_workers=0 if test else 2),strict=True):
            _,row=step(net,dec,batch,lp)
            rows.append(dict(seq=item[0],frame=item[1],**row))
        avg={k:np.mean([r[k] for r in rows]) for k in ('psnr','ssim','vgg192','source_psnr','voxels','gaussians','support','alpha')}
        write(dest,dict(step=i,avg=avg,rows=rows))
        print('val',arm,i,avg,flush=True)
        dec.train()
    if start in NODES:validate(start)
    rows=schedule['train'][start:2 if test else cfg['steps']]
    loader=DataLoader(SceneClips(rows),batch_size=None,num_workers=0 if test else 3,pin_memory=True)
    stamp=time.monotonic()
    with (out/f'train_{start:06}_{time.time_ns()}.jsonl').open('x',buffering=1) as log:
        for i,(item,batch) in enumerate(zip(rows,loader,strict=True),start+1):
            lr=1e-4 if i<=12000 else 1e-5+4.5e-5*(1+math.cos(math.pi*(i-12000)/8000))
            optimizer.param_groups[0]['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,row=step(net,dec,batch,lp)
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(dec.parameters(),1.,error_if_nonfinite=True))
            if i<=2:
                assert norm>0 and all(p.grad is None for p in net.parameters())
                for branch in [dec.bank.shape,dec.bank.color,dec.bank.score,dec.readout,dec.scene]:
                    assert any(p.grad is not None and p.grad.abs().max()>0 for p in branch.parameters())
            optimizer.step()
            record=dict(step=i,seq=item[0],frame=item[1],lr=lr,norm=norm,seconds=time.monotonic()-stamp,
                        peak_mib=torch.cuda.max_memory_allocated()/2**20,**row)
            log.write(json.dumps(record,allow_nan=False)+'\n')
            if i<=2 or i%100==0:print(arm,record,flush=True)
            if i%1000==0 or (test and i==2):save(i)
            if i in NODES:validate(i)
            stamp=time.monotonic()
    frozen()
    print(arm,'done',flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ('test','run')
    main(sys.argv[2],sys.argv[1]=='test')
