"""TartanAir matched temporal queries. Use extra timestamps inside the same input interval."""
from transfer_pose_test import *
from indoor_inputs_1216 import CACHE,lz4
from indoor_train_1216 import pp
from tartanair_gaussian_data import pose_matrix

def mid(p):
    return queries(dict(fitted_c2w=p[None],metric_scale=1.))

def log(p):
    return pp.from_matrix(p,ltype=pp.SE3_type,atol=1e-4,rtol=1e-4).Log().tensor()
def exp(z):
    return pp.se3(z).Exp().matrix()
def corrections(dense,anchors):
    # Express each residual in the local interpolated frame. Normalize scale by source path length.
    a=dense[::2]
    res=torch.linalg.solve(mid(a),dense[1::2])
    def length(p):return p[:,:3,3].diff(dim=0).norm(dim=-1).sum()
    res[:,:3,3]*=length(anchors)/length(a).clamp_min(1.e-6)
    return res
def variants_q(p,dense,wrong):
    base=mid(p)
    delta=corrections(dense,p)
    full=base@delta
    rot=base.clone();rot[:,:3,:3]=full[:,:3,:3]
    pos=base.clone();pos[:,:3,3]=full[:,:3,3]
    # Uniform Catmull-Rom in the same absolute log coordinates as the original interpolation.
    z=log(p)
    pad=torch.cat([2*z[:1]-z[1:2],z,2*z[-1:]-z[-2:-1]])
    cubic=exp((-pad[:-3]+9*pad[1:-2]+9*pad[2:-1]-pad[3:])/16)
    return dict(base=base,cubic=cubic,corrected=full,rot=rot,trans=pos,
                shuffled=base@corrections(wrong,p))
def errors(q,ref):
    d=torch.linalg.solve(ref,q)
    rr=torch.rad2deg(torch.acos(((d[:,:3,:3].diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)))
    return dict(rot=float(rr.mean()),cm=float(d[:,:3,3].norm(dim=1).mean()*100))
def true_poses(item):
    name,i=item[:2]
    track=np.load(DOC/'poses'/(name+'.npy'))
    p=np.stack([pose_matrix(r) for r in track[i:i+15]])
    return torch.from_numpy(np.linalg.solve(p[:1],p)).float().cuda()
@torch.inference_mode()
def main():
    torch.set_num_threads(2); cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.57)
    net,models,check,cfg=init_all(['sharp'])
    m=models['sharp'].eval()
    cp=RUN/'formal/sharp/step_020000.pt'
    assert digest(cp)==read(DOC/'selection.json')['results']['sharp']['checkpoint']
    m.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu')['decoder'])
    lp=PerceptualMetrics('cuda')
    plan=read(PLAN)['native']
    dst=DOC/'midpoint.json'
    sha=digest(Path(__file__))
    out=read(dst) if dst.exists() else dict(code=sha,head=digest(cp),rows=[])
    assert out['code']==sha
    reference=read(DOC/'pose_test.json')['rows']
    todo=plan[len(out['rows']):]
    for item,batch in zip(todo,DataLoader(Views(todo),batch_size=None,num_workers=2),strict=True):
        name,i=item[:2]
        v,ct,k,y=prepare(batch,item)
        folder=CACHE/name
        ids=list(range(i+1,i+15,2))
        counts=read(folder/'counts.json')
        assert min(counts[str(t)] for t in ids)>=1000
        extra=torch.from_numpy(np.stack([np.frombuffer(lz4.frame.decompress((folder/f'v{t}').read_bytes()),np.float32) for t in ids])).reshape(7,5,480,640).cuda()
        allv=v.new_empty((15,*v.shape[1:]))
        allv[::2]=v;allv[1::2]=extra
        feat,d,c,p=frozen_geometry(net,v)
        pred=m(feat,v,ct,d,c,p,k)
        dense=frozen_geometry(net,allv)[-1]
        allv[1::2]=extra.roll(3,0)
        wrong=frozen_geometry(net,allv)[-1]
        poses=variants_q(p,dense,wrong)
        # Following uses labels only to evaluate corrections in a true-anchor system.
        gt=true_poses(item)
        truth_q=variants_q(gt[::2],dense,wrong)
        row=dict(scene=name,i=i,counts=[counts[str(t)] for t in ids],pose={},nvs={})
        for tag,q in poses.items():
            row['pose'][tag]=errors(truth_q[tag],gt[1::2])
            imgs,_,_=project(pred,q,y['ks'].expand(7,3,3))
            row['nvs'][tag]=quality(imgs,y['interior'],lp)
        r=reference[len(out['rows'])]
        assert (name,i)==(r['scene'],r['i'])
        assert abs(row['nvs']['base']['cal']-r['sharp']['joint']['cal'])<.003
        assert abs(row['pose']['base']['cm']-r['trans_error'])<.002
        out['rows'].append(row)
        write(dst,out)
        print(len(out['rows']),row['pose']['corrected'],[round(z['cal'],3) for z in row['nvs'].values()],flush=True)
    check()
if __name__=='__main__':main()
