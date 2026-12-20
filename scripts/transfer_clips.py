"""Paired TartanAir event crops and future queries. Camera labels stay on the supervision side."""
import random,json,hashlib,collections
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scene_data import SceneClips
from scene_counts import COUNTS,ROOT
from indoor_inputs_1216 import CACHE,MAN,SPLIT,lz4
from tartanair_gaussian_data import pose_matrix,MODEL_K,resize_intrinsics
DOC=ROOT/'md/nextplan/1217_transfer'
PLAN=DOC/'plan.json'
FRAMES=[15,17,20]
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    src=DOC.parent/'1217_scene/schedule.json'
    old=json.loads(src.read_bytes())
    rng=random.Random(179)
    groups=collections.defaultdict(list)
    def eligible(row):return row[1]+max(FRAMES)<MAN['sequences'][row[0]]['frames']
    for row in old['train']:
        if eligible(row):groups[row[0].split('/')[0]].append(row)
    def add(row,seed,kind):
        s,i=row
        if not eligible(row):
            assert kind=='train'
            s,i=rng.choice(groups[s.split('/')[0]])
        x=random.Random(seed)
        if kind=='native' or (kind=='train' and x.random()<.32):
            box=[0,0,640,480]
        else:
            w=x.randrange(384,596,4)
            height=x.randrange(192,344,4)
            left=x.randint((640-w)//4,3*(640-w)//4)
            top=x.randint((480-height)//4,3*(480-height)//4)
            box=[left,top,w,height]
        # Synthetic sensor variations are paired across all arms. No evaluation statistics are read.
        if kind=='native' or (kind=='train' and x.random()<.38): response=[1.,0.,0.,0.]
        else:response=[2**x.uniform(-.5,3.2),x.uniform(-.28,.28),x.uniform(.01,.26),x.uniform(.0001,.0009)]
        return [s,i,box,response,seed]
    train=[add(r,120000+j,'train') for j,r in enumerate(old['train'])]
    dev=[add(r,330000+j,'future') for j,r in enumerate(old['val'])]
    native=[add(r,530000+j,'native') for j,r in enumerate(old['val'])]
    assert {r[0] for r in train}==set(SPLIT['train'])
    assert {r[0] for r in dev}==set(SPLIT['val'])
    assert len(train)==20000 and len(dev)==len(native)==48
    info={}
    for s in SPLIT['train']+SPLIT['val']:
        env,seq=s.split('/')
        pf=Path('/data/userwj/datasets/TartanAirV2_extracted')/env/'Data_easy'/seq/'pose_lcam_front_10hz.txt'
        arr=np.loadtxt(pf)
        assert arr.shape==(MAN['sequences'][s]['frames'],7)
        dst=DOC/'poses'/env/(seq+'.npy')
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():np.save(dst,arr)
        np.testing.assert_array_equal(np.load(dst),arr)
        info[s]=dict(poses=h(dst),raw=h(pf),counts=h(COUNTS/s/'audit.json'),packets=h(CACHE/s/'counts.json'))
    plan=dict(train=train,future=dev,native=native,files=info,base=h(src))
    buf=json.dumps(plan,separators=(',',':')).encode()
    if PLAN.exists():assert buf==PLAN.read_bytes()
    else:PLAN.write_bytes(buf)
    print(len(train),len(dev),len(set((s,i) for s,i,*_ in train)),h(PLAN))
class Views(SceneClips):
    def __init__(self,rows):
        super().__init__([r[:2] for r in rows])
        self.items=rows
        self.tracks={}
    def __getitem__(self,index):
        s,i,box,resp,seed=self.items[index]
        v,y,ns,ct=super().__getitem__(index)
        if s not in self.tracks:self.tracks[s]=np.load(DOC/'poses'/(s+'.npy'))
        track=self.tracks[s]
        poses=np.stack([pose_matrix(track[i+j]) for j in [*range(0,15,2),*FRAMES]])
        poses=np.linalg.solve(poses[0],poses)
        future=np.stack([np.frombuffer(lz4.frame.decompress((CACHE/s/f'g{i+j}').read_bytes()),np.uint8).reshape(480,640) for j in FRAMES])
        events=int(round(ct.double().sum().item()*4/3))
        return v,ct,y,torch.from_numpy(future),torch.from_numpy(poses),ns,events
@torch.no_grad()
def prepare(batch,item):
    v,ct,y,future,gt,ns,events=batch
    assert len(ns)==8 and min(ns)>=1000
    _,i,box,(amp,bias,noise,hot),seed=item
    l,t,w,h=box
    def crop(x):
        if w==640:return x
        return F.interpolate(x[...,t:t+h,l:l+w],(480,640),mode='bilinear',align_corners=False)
    v,ct,y,future,gt=[z.cuda(non_blocking=True) for z in (v,ct,y,future,gt)]
    v=crop(v)
    ct=crop(ct)
    y=y.float()/255
    yy=crop(y[:,None])[:,0]
    if noise>0:
        rng=torch.Generator(device='cuda').manual_seed(seed)
        def uniform(*sz):return torch.rand(*sz,device='cuda',generator=rng)
        # One synthetic response field per sensor, shared across times.
        defect=(uniform(1,1,480,640)<hot).float()
        impulse=defect*uniform(1,1,480,640)*50
        polarity=(uniform(1,1,480,640)<.5).float()
        defect_pair=torch.cat((polarity,1-polarity),1)*impulse
        fixed=(uniform(1,1,480,640)-.5)*.4
        ct=ct*(1+fixed)*ct.new_tensor([1+bias,1-bias])[None,:,None,None]*amp
        ct=ct+defect_pair+(uniform(*ct.shape)<noise).float()
        # Augment the short-packet signal too, with a lower expected count in a 20 ms packet.
        v=(v+v.abs()*bias)*(1+fixed)*(amp**.5)+impulse*(2*polarity-1)*.02
    native=MODEL_K.copy()
    native[0,2]-=l
    native[1,2]-=t
    k=torch.as_tensor(resize_intrinsics(native,(w,h),(504,378)),device='cuda',dtype=torch.float32)
    ks=torch.as_tensor(resize_intrinsics(native,(w,h),(640,480)),device='cuda',dtype=torch.float32)
    kq=torch.as_tensor(MODEL_K,device='cuda',dtype=torch.float32).clone()
    ks[:2,2]+=.5
    kq[:2,2]+=.5
    return v,ct,k,dict(src=yy[::2],interior=yy[1::2],future=future.float()/255,gt=gt,ks=ks,kq=kq,ns=ns,events=events)

@torch.no_grad()
def label_queries(poses,labels):
    # Rendering supervision only. Identical center-based Sim(3) convention to real future evaluation.
    x=poses[:,:3,3].double()
    ref=labels['gt']
    y=ref[:8,:3,3]
    a,b=x-x.mean(0),y-y.mean(0)
    u,d,v=torch.linalg.svd(b.T@a)
    sig=d.new_ones(3)
    sig[-1]=torch.linalg.det(u@v).sign()
    R=(u*sig)@v
    scale=(d@sig)/a.square().sum().clamp_min(1e-12)
    scale=scale.clamp_min(1e-6)
    off=y.mean(0)-scale*(R@x.mean(0))
    q=ref[8:].clone()
    q[:,:3,:3]=R.T@q[:,:3,:3]
    q[:,:3,3]=(q[:,:3,3]-off)@R/scale
    return q.float()
if __name__=='__main__':generate()
