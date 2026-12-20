"""Exploratory post-hoc cross-domain interventions. No checkpoint selection or updates."""
from temporal_eval import *
from sharp_terms import assess
import hashlib

def replica_score(cloud,p,s,original):
    info,_,knots=rep.inputs(s)
    _,_,ids,times,paths=rep.evidence(info,knots)
    size,k=rep.calibration(info)
    k[:2,2]+=.5
    kr=torch.from_numpy(k).float().cuda()[None]
    views=rep.interpolate(p.cpu(),knots,times)
    imgs=[]
    matches=0
    for view,row in zip(views,original['rows'],strict=True):
        img=rep.render_replica_view(cloud,view.cuda()[None],kr,size)
        buf=rep.imageio.imwrite('<bytes>',(img.cpu().numpy()*255).astype(np.uint8),format='jpeg')
        matches+=hashlib.sha256(buf).hexdigest()==row['jpeg_sha256']
        imgs.append(cv2.imdecode(np.frombuffer(buf,np.uint8),0))
    gt=torch.from_numpy(np.stack([cv2.imread(str(t),0) for t in paths])).float().cuda()/255
    return torch.from_numpy(np.stack(imgs)).float().cuda()/255,gt,matches

@torch.inference_mode()
def main(gpu):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.83)
    cv2.setNumThreads(1)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    path=EXPERIMENT/'formal'/arm/'step_020000.pt'
    head=digest(path)
    assert read(NOTE/'selection.json')['results'][arm]['head']==head
    st=torch.load(path,weights_only=True,map_location='cpu')
    assert st['config']==cfg and st['step']==20000
    m.load_state_dict(st['decoder'],strict=True)
    m.eval().requires_grad_(False)
    out=NOTE/(arm+'_posthoc.json')
    program=digest(Path(__file__))
    report=read(out) if out.exists() else dict(checkpoint=head,program=program,scenes={})
    assert report['program']==program and report['checkpoint']==head
    for s in REPLICA+TUM:
        if s in report['scenes']:continue
        old=read(OUT/s/arm/'result.json')
        v,x,ct,k=stream(s)
        geo=frozen_geometry(net,v)
        with np.load(EXTERNAL/(s+'.npz')) as f:
            data={key:f[key] for key in f.files if key!='vox'}
        vals={}
        for mode in ('full','fixed','no_fusion','reverse','identity','linear'):
            pred=m(geo,v,x,ct,k,mode)
            cloud={key:pred[key].float() for key in rep.MAP_KEYS}
            p=pred['poses']
            idx=int(s in REPLICA)
            est=p[idx:].cpu().double().numpy()
            if s in REPLICA:
                imgs,gt,matches=replica_score(cloud,p,s,old)
            else:
                scale,r,b,errors=similarity(est,data['ref'])
                q=query_in_method_frame(data['queries'],r,b,scale)
                imgs=render(tuple(cloud[key][0] for key in CLOUD),dict(packed=False,eps2d=.25),q,data['outK'],640,480)
                gt=torch.from_numpy(data['targets']).float().cuda()/255
                matches=None
            stats=assess(imgs,gt)
            stats.update(**pose_metrics(est,data['ref'][idx:]),gaussians=pred['total'],identical_jpegs=matches)
            vals[mode]=stats
            if mode=='full':
                assert abs(stats['cal']-old['scores']['log_affine']['psnr_pooled'])<.01,(s,stats,old['scores'])
            del pred,cloud
        print(arm,s,{k:round(r['cal'],4) for k,r in vals.items()})
        report['scenes'][s]=vals
        write(out,report)
    check()
if __name__=='__main__':main(int(sys.argv[1]))
