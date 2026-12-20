"""TartanAir dev, paired 8 source views at 5 Hz. Inference only."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import torch
from torch.nn.functional import interpolate
from scipy.spatial.transform import Rotation
from tartanair_data import TartanAirSequence, DEV_ENVIRONMENTS
from tartanair_gaussian_data import pose_matrix
from event_dvlt import EventDVLT, fit_scene_rays, voxelize

ROOT=Path(__file__).resolve().parents[1]
PROTO=ROOT/'md/nextplan/1215_indoor_protocol'
OUT=ROOT/'results/geometry_dev_1216'
BASE=Path('/data/userwj/epf-runs')
INDOOR=BASE/'tartanair_1215/geometry_B_504_base_saag_realm_20k'
def read(p): return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False)+'\n')
    tmp.replace(p)

def plan():
    man=read(PROTO/'tartanair_manifest.json')
    val=read(PROTO/'review/split_45.json')['val']
    assert len(val)==19 and val==man['split']['val'] and {v.split('/')[0] for v in val}==set(DEV_ENVIRONMENTS)
    clips={}
    for seq in val:
        info=man['sequences'][seq]
        bad=set(info['packet_counts']['frames_below_min_events_list'])
        groups=[]
        for offset in (1,2):
            window=[]
            for i in range(offset,info['frames'],2):
                if i in bad:
                    window=[]
                else:
                    window.append(i)
                    if len(window)==8:
                        groups.append(window)
                        window=[]
        clips[seq]=sorted(groups)
    return clips

def posescore(est,ref):
    x,y=est[:,:3,3],ref[:,:3,3]
    a,b=x-x.mean(0),y-y.mean(0)
    u,d,v=np.linalg.svd(b.T@a)
    signs=np.array([1.,1.,np.sign(np.linalg.det(u@v))])
    rot=(u*signs)@v
    scale=(d@signs)/(a*a).sum()
    assert np.isfinite(scale) and scale>0
    ate=np.linalg.norm(scale*a@rot.T-b,axis=1)
    def delta(p):
        return np.linalg.solve(p[:-1],p[1:])
    de,dt=delta(est),delta(ref)
    de[:,:3,3]*=scale
    err=np.linalg.solve(dt,de)
    trans=np.linalg.norm(err[:,:3,3],axis=1)
    angle=np.degrees(Rotation.from_matrix(err[:,:3,:3]).magnitude())
    return dict(pose_scale=float(scale),ate2=(ate**2).tolist(),rpet2=(trans**2).tolist(),rper2=(angle**2).tolist())

@torch.inference_mode()
def main(shard):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(10)
    clips=plan()
    hashes=read(PROTO/'review/replay_20k.json')['step_hashes']
    paths={'drive':Path(read(BASE/'ray_research_504_1209/spatial_control_train/config.json')['geometry_checkpoint']),
           'ta12':INDOOR/'step_012000.pt','ta20':INDOOR/'step_020000.pt'}
    ids={k:digest(p) for k,p in paths.items()}
    assert ids==dict(drive='8e866eecf4466c15eead4eb1a4b751270cf5c79dc826842bac34b61947e55de2',
                     ta12=hashes['step_012000.pt'],ta20=hashes['step_020000.pt'])
    OUT.mkdir(exist_ok=True,parents=True)
    meta=dict(script=digest(Path(__file__)),ids=ids,clips=clips)
    write(OUT/f'meta{shard}.json',meta)
    nets={}
    for key,path in paths.items():
        net=EventDVLT(Path('/data/userwj/checkpoints/epf')).cuda().eval()
        state=torch.load(path,map_location='cpu',weights_only=True)
        cfg=state['config']
        assert state['step']==(12000 if key=='ta12' else 20000)
        assert not cfg['f3'] and cfg['realm'] and not set(cfg['train'])&set(clips)
        assert cfg.get('eventscape') if key=='drive' else cfg['val']==list(clips) and cfg['image_size']==504
        expected={n for n,p in net.named_parameters() if p.requires_grad and n!='log_metric_scale' and
                  not n.startswith(('event_adapter.','gs_head.','geometry_features.','field_features.'))}
        assert set(state['model'])==expected
        net.load_state_dict(state['model'],strict=False)
        nets[key]=net.requires_grad_(False)
    field=torch.zeros(1,8,32,96,128,device='cuda')
    total=0
    start=time.time()
    for seq,windows in clips.items():
        src=TartanAirSequence('/data/userwj/datasets/TartanAirV2',seq,image_size=(378,504))
        try:
            poses=np.loadtxt(src.pose_10hz_path)
            for j,frames in enumerate(windows):
                if j%2!=shard: continue
                dest=OUT/(seq.replace('/','_')+f'_{frames[0]:06}.json')
                if dest.exists():
                    rec=read(dest)
                    assert rec['script']==meta['script'] and rec['ids']==ids and rec['frames']==frames
                    continue
                voxel=torch.stack([voxelize(src.packet(i)) for i in frames])[None].cuda()
                gt=torch.from_numpy(np.stack([src.depth(i) for i in frames])).cuda()
                ref=np.stack([pose_matrix(poses[i]) for i in frames])
                mask=gt.isfinite()&(gt>.1)&(gt<=200)
                assert mask.flatten(1).any(1).all()
                y=gt[mask]
                row=dict(seq=seq,frames=frames,script=meta['script'],ids=ids,valid=len(y),ref=ref.tolist(),
                         events=sum(src.ends[i][1]-src.ends[i][0] for i in frames),scores={})
                for key,net in nets.items():
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        tokens,pos,_=net.geometry(voxel,field,steps=16,image_size=(378,504))
                        raw=net.backbone._decode(tokens,378,504,1,8,pos)
                    c2w,_=fit_scene_rays(raw,378,504,deterministic=True)
                    est=c2w[0].double().cpu().numpy()
                    z=interpolate(raw['depth'][0].permute(0,3,1,2).float(),(480,640),mode='bilinear',align_corners=False)[:,0][mask]
                    assert torch.isfinite(z).all() and z.min()>0
                    scale=(y/z).median()
                    ratio=z*scale/y
                    row['scores'][key]=dict(absrel=float((ratio-1).abs().mean()),delta1=float((torch.maximum(ratio,1/ratio)<1.25).float().mean()),
                        depth_scale=float(scale),raw_absrel=float((z/y-1).abs().mean()),est=est.tolist(),**posescore(est,ref))
                write(dest,row)
                total+=1
                if total==1 or total%20==0:
                    print(total,seq,frames[0],round(time.time()-start,1),torch.cuda.max_memory_allocated(),flush=True)
        finally:
            src.close()
    print('done',shard,total,flush=True)

if __name__=='__main__': main(int(sys.argv[1]))
