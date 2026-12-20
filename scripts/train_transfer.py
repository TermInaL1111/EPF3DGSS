"""Matched TartanAir warm starts. Four independent decoders share only a frozen geometry pass per GPU."""
from pathlib import Path
import sys,time,math,json,hashlib,cv2
from contextlib import ExitStack
import torch,numpy as np
from torch.nn import functional as F
from torch.utils.data import DataLoader
from gsplat import rasterization
from train_scene import init,RUN as OLD,digest,read,write,ROOT,queries,gray_metrics,PerceptualMetrics,frozen_geometry
from transfer_voxels import TransferDecoder,ARMS,CLOUD
from transfer_clips import Views,prepare,label_queries,PLAN,DOC
from sharp_terms import assess,gradient

RUN=OLD.parent/'transfer_real'
PARENT=OLD/'formal/graph/step_020000.pt'
GROUP=[('control','fov','norm','band'),('far','adaptive','rawfull','sharp')]
FILES=['transfer_bank.py','transfer_voxels.py','scripts/train_transfer.py','scripts/transfer_clips.py','scripts/sharp_terms.py','scripts/transfer_run.sh']
STEPS=20000
def init_all(arms):
    net,old,check,cfg=init('graph')
    assert digest(PARENT)=='59888a7931acb5c850204635580a4d8793be1a6bc3b92147db1d4490710220b2'
    st=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert st['config']==cfg and st['step']==20000
    assert digest(PLAN)=='b14f15a655fc2c7f44c12bf4acdf85ac89573083fe801a455bfa1be0645165a5'
    models={};configs={}
    for a in arms:
        torch.manual_seed(193)
        m=TransferDecoder(a)
        missing,unexpected=m.load_state_dict(st['decoder'],strict=False)
        assert not unexpected and all(k.startswith(('far.','bank.gate.','haar.')) for k in missing)
        configs[a]=dict(geometry=cfg['geometry'],parent=digest(PARENT),steps=STEPS,arm=a,seed=193,plan=digest(PLAN),
                        code={s:digest(ROOT/s) for s in FILES},params=sum(p.numel() for p in m.parameters()),
                        initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest())
        models[a]=m.cuda()
    return net,models,check,configs

def project(pred,q,K):
    attrs=[pred[key][0].float().contiguous() for key in CLOUD]
    gray=attrs[-1]
    indicator=(torch.arange(len(gray),device=gray.device)<pred['gaussian_count']).float()
    attrs[-1]=torch.cat((gray,indicator[:,None]),1)
    img,alpha,_=rasterization(*attrs,q.inverse(),K.contiguous(),640,480,packed=False,eps2d=.25)
    return img[...,0],alpha[...,0],img[...,1]

def multiscale(x,y):
    result=0
    xy=torch.cat((x,y))
    for _ in range(3):
        u,v=gradient(xy).chunk(2)
        result=result+(u-v).abs().mean()
        xy=F.avg_pool2d(xy[:,None],2)[:,0]
    return result

def forward(m,geo,v,ct,k,labels,lp,mode):
    feat,d,c,p=geo
    pred=m(feat,v,ct,d,c,p,k)
    mid=queries(dict(fitted_c2w=p[None],metric_scale=1.))
    q=mid
    K=labels['ks'].expand(7,3,3)
    gt=labels['interior']
    if mode=='future' or (mode=='train' and m.future):
        fq=label_queries(p,labels)
        fk=labels['kq'].expand(3,3,3)
        fgt=labels['future']
        if mode=='future':q,K,gt=fq,fk,fgt
        else:q,K,gt=[torch.cat([a[::2],b]) for a,b in zip([mid,K,gt],[fq,fk,fgt])]
    image,alpha,fg=project(pred,q,K)
    diff=image-gt
    psnr,ssim=gray_metrics(image,gt)
    residual=pred['source']-labels['src']
    src=residual.abs().mean()+.25*(residual.diff(dim=-1).abs().mean()+residual.diff(dim=-2).abs().mean())
    coverage=-fg[:4 if m.future and mode=='train' else len(fg)].clamp(1e-5,1).log().mean()
    reduced=F.interpolate(torch.stack((image,gt),1),size=(192,256),mode='area')
    vgg=lp.vgg_loss(*reduced.unbind(1))
    l1=diff.abs().mean()
    mse=diff.square().mean()
    loss=.8*l1+.2*(1-ssim.mean())+mse+.1*vgg+.02*coverage+.5*src
    band=image.new_zeros(())
    if m.bank.detail:
        band=multiscale(image,gt)+.35*multiscale(pred['source'],labels['src'])
        loss=loss+1.25*band
    info=dict(loss=loss,direct=psnr.mean(),ssim=ssim.mean(),vgg192=vgg,coverage=coverage,l1=l1,mse=mse,
              support=pred['multi'],gain=pred['gain'],alpha=alpha.mean(),foreground=fg.mean(),beta=pred['beta'],
              rms=pred['rms'],observed=pred['observed'],band=band,source=src)
    row=dict(voxels=pred['voxels'],parents=pred['parents'],splits=pred['split'],front=pred['gaussian_count'],
             total=pred['total'],**{key:float(t.detach()) for key,t in info.items()})
    if mode!='train':row.update(assess(image,gt))
    return loss,row

def main(gpu,test):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.8)
    plan=read(PLAN)
    arms=GROUP[gpu]
    net,models,check,cfg=init_all(arms)
    opts={a:torch.optim.AdamW(models[a].parameters(),lr=4e-5) for a in arms}
    folder=RUN/('test' if test else 'formal')
    snaps=[]
    for a in arms:
        out=folder/a
        out.mkdir(parents=True,exist_ok=True)
        file=out/'config.json'
        if file.exists() and not test:assert read(file)==cfg[a]
        else:write(file,cfg[a])
        snaps.append({int(f.stem[5:]) for f in out.glob('step_*.pt')})
    start=max(set.intersection(*snaps),default=0) if not test else 0
    if start:
        for a in arms:
            st=torch.load(folder/a/f'step_{start:06}.pt',map_location='cpu',weights_only=True)
            assert st['step']==start and st['config']==cfg[a]
            models[a].load_state_dict(st['decoder'])
            opts[a].load_state_dict(st['optimizer'])
    lp=PerceptualMetrics('cuda')
    def batches(rows):
        loader=DataLoader(Views(rows),batch_size=None,pin_memory=True,num_workers=0 if test else 3)
        for item,batch in zip(rows,loader,strict=True):
            v,ct,k,labels=prepare(batch,item)
            geo=frozen_geometry(net,v)
            yield item,(geo,v,ct,k,labels,lp)
    def save(i):
        check()
        for a in arms:
            dest=folder/a/f'step_{i:06}.pt'
            torch.save(dict(config=cfg[a],step=i,decoder=models[a].state_dict(),optimizer=opts[a].state_dict()),dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
    @torch.no_grad()
    def validate(i):
        for mode in ('native','future'):
            dst={a:folder/a/f'{mode}_{i:06}.json' for a in arms}
            if not test and all(p.exists() for p in dst.values()):continue
            val={a:[] for a in arms}
            for item,data in batches(plan[mode][:1 if test else 48]):
                for a in arms:
                    m=models[a].eval()
                    _,row=forward(m,*data,mode)
                    val[a].append(dict(seq=item[0],frame=item[1],**row))
                    m.train()
            for a in arms:
                avg={k:float(np.mean([r[k] for r in val[a]])) for k in val[a][0] if k not in ('seq','frame')}
                write(dst[a],dict(step=i,avg=avg,rows=val[a]))
                print('val',mode,a,i,{k:round(avg[k],5) for k in ['cal','edge_f1','alpha','foreground','total','splits']},flush=True)
    if start%4000==0:validate(start)
    rows=plan['train'][start:2 if test else STEPS]
    with ExitStack() as stack:
        logs={a:stack.enter_context((folder/a/f'train_{start:06}_{time.time_ns()}.jsonl').open('x',buffering=1)) for a in arms}
        stamp=time.monotonic()
        for i,(item,data) in enumerate(batches(rows),start+1):
            lr=5e-6+1.75e-5*(1+math.cos(math.pi*(i-1)/(STEPS-1)))
            info={}
            for a in arms:
                m,o=models[a],opts[a]
                o.param_groups[0]['lr']=lr
                o.zero_grad(set_to_none=True)
                loss,row=forward(m,*data,'train')
                loss.backward()
                norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
                if i<=2:
                    assert norm>0 and all(p.grad is None for p in net.parameters())
                    branches=[m.bank.shape,m.bank.color,m.bank.score,m.readout,m.scene]
                    if m.complete:branches.append(m.far.predict)
                    if m.bank.detail:branches.extend([m.haar,m.bank.gate])
                    for b in branches:assert any(t.grad is not None and t.grad.abs().max()>0 for t in b.parameters()),(a,b)
                o.step()
                labels=data[4]
                record=dict(step=i,seq=item[0],frame=item[1],seed=item[-1],lr=lr,norm=norm,
                            events=labels['events'],counts=labels['ns'],seconds=time.monotonic()-stamp,**row)
                logs[a].write(json.dumps(record,allow_nan=False)+'\n')
                info[a]=round(row['direct'],3)
                del loss
            if i<=2 or i%100==0:print('step',i,info,'sec',round(time.monotonic()-stamp,3),'MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
            if i%1000==0 or (test and i==2):save(i)
            if i%4000==0:validate(i)
            stamp=time.monotonic()
    check()
    print(arms,'done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2]=='test')
