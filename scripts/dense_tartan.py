"""Paired 8 and 15 packet inference. Labels used only after map construction."""
from transfer_midpoint import *
from transfer_clips import label_queries
from tartanair_gaussian_data import decode_depth
import torch.nn.functional as F

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.57)
    net,models,check,cfg=init_all(['sharp'])
    m=models['sharp'].eval()
    cp=RUN/'formal/sharp/step_020000.pt'
    assert digest(cp)==read(DOC/'selection.json')['results']['sharp']['checkpoint']
    m.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu')['decoder'])
    lp=PerceptualMetrics('cuda')
    plan=read(PLAN)['native']
    dst=DOC.parent/'1220_dense/tartan.json'
    out=dict(code=digest(Path(__file__)),head=digest(cp),rows=[])
    for item,batch in zip(plan,DataLoader(Views(plan),batch_size=None,num_workers=2),strict=True):
        name,i=item[:2]
        v,ct,k,y=prepare(batch,item)
        folder=CACHE/name
        extra=torch.from_numpy(np.stack([np.frombuffer(lz4.frame.decompress((folder/f'v{t}').read_bytes()),np.float32) for t in range(i+1,i+15,2)])).reshape(7,5,480,640).cuda()
        allv=v.new_empty((15,*v.shape[1:]))
        allv[::2]=v
        allv[1::2]=extra
        row=dict(scene=name,i=i)
        for tag,inputs,stride in [('sparse',v,1),('dense',allv,2)]:
            feat,depth,c,p=frozen_geometry(net,inputs)
            d=depth[::stride].contiguous()
            a=p[::stride].contiguous()
            pred=m([x[::stride].contiguous() for x in feat],v,ct,d,c[::stride].contiguous(),a,k)
            track=true_poses(item).double()
            labels=dict(gt=torch.cat((track[::2],track[1::2])))
            qs=dict(linear=mid(a),given=label_queries(a,labels))
            if stride==2:qs['direct']=p[1::2]
            res=dict(n=int(pred['total']),source=estimate(a,track[::2]),nvs={})
            for qname,q in qs.items():
                imgs,_,_=project(pred,q,y['ks'].expand(7,3,3))
                res['nvs'][qname]=quality(imgs,y['interior'],lp)
            env,seq=name.split('/')
            folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/env/'Data_easy'/seq/'depth_lcam_front'
            raw=np.stack([cv2.resize(decode_depth(folder/f'{j:06}_lcam_front_depth.png'),(640,480),
                                     interpolation=cv2.INTER_NEAREST) for j in range(i,i+15,2)])
            gt=torch.from_numpy(raw).cuda()
            mask=(gt>.1)&(gt<=200)&gt.isfinite()
            z=F.interpolate(d[:,None],(480,640),mode='bilinear',align_corners=False)[:,0][mask]
            ratio=(z*(gt[mask]/z.clamp_min(1.e-6)).median()/gt[mask]).clamp_min(1.e-5)
            res.update(absrel=float((ratio-1).abs().mean()),delta1=float((torch.maximum(ratio,1/ratio)<1.25).float().mean()))
            row[tag]=res
        out['rows'].append(row)
        write(dst,out)
        print(len(out['rows']),row['dense']['nvs']['direct']['cal'])
    check()
if __name__=='__main__':run()
