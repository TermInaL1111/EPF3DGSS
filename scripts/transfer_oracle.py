"""Post-hoc factorial test on the previous head and native validation only. Never rank these runs."""
import cv2,torch,numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train_transfer import PARENT,init,read,write,PLAN,DOC,frozen_geometry,prepare,Views,queries,project
from sharp_terms import assess
from pathlib import Path
from tartanair_gaussian_data import decode_depth,pose_matrix

def truth(item,depth):
    name,i=item[:2]
    e,s=name.split('/')
    folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/e/'Data_easy'/s/'depth_lcam_front'
    arr=np.stack([decode_depth(folder/f'{j:06}_lcam_front_depth.png') for j in range(i,i+15,2)])
    raw=torch.from_numpy(arr).cuda()
    assert raw.isfinite().all() and raw.median()>0
    scale=depth.median()/raw.median()
    gt=F.interpolate(raw[:,None],depth.shape[-2:],mode='nearest-exact')[:,0].clamp(.05,100)*scale
    track=np.load(DOC/'poses'/(name+'.npy'))
    poses=np.stack([pose_matrix(r) for r in track[i:i+15]])
    poses=np.linalg.solve(poses[0],poses)
    poses=torch.from_numpy(poses).float().cuda()
    poses[:,:3,3]*=scale
    return gt,poses,float((raw>100).float().mean())

@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    net,dec,check,cfg=init('graph')
    st=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert st['config']==cfg
    dec.load_state_dict(st['decoder'])
    dec.eval()
    captured=[]
    hook=dec.bank.register_forward_pre_hook(lambda bank,args:captured.append(args[0]))
    dev=read(PLAN)['native']
    dst=DOC/'oracle.json'
    rows=read(dst)['rows'] if dst.exists() else []
    for item,batch in zip(dev[len(rows):],DataLoader(Views(dev[len(rows):]),batch_size=None,num_workers=2),strict=True):
        v,ct,k,y=prepare(batch,item)
        features,d,c,p=frozen_geometry(net,v)
        captured.clear()
        pred=dec(features,v,ct,d,c,p,k)
        fused=captured[0]
        src=pred['source']
        gt,track,clip=truth(item,d)
        data=dict(seq=item[0],frame=item[1],clip=clip)
        def quality(tag,m,q):
            imgs,alpha,_=project(m,q,y['ks'].expand(len(q),3,3))
            data[tag]=dict(alpha=float(alpha.mean()),n=m['gaussian_count'],**assess(imgs,y['interior']))
        def sample(p):return queries(dict(fitted_c2w=p[None],metric_scale=1.))
        pooled=F.interpolate(F.avg_pool2d(src[:,None],4),(480,640),mode='bilinear',align_corners=False)[:,0]
        data['source']=assess(src,y['src'])
        data['avg4']=assess(pooled,y['src'])
        quality('event',pred,sample(p))
        repro,_,_=project(pred,p,y['ks'].expand(8,3,3))
        data['raster_source']=assess(repro,y['src'])
        for tag,radiance,dep,poses in [('gray',y['src'],d,p),('geo',src,gt,track[::2]),('both',y['src'],gt,track[::2])]:
            cloud=dec.bank(fused,radiance[:,None],dep,c,poses,k)
            quality(tag,cloud,sample(poses))
            if tag=='both':quality('exact',cloud,track[1::2])
            del cloud
        rows.append(data)
        print(len(rows),data['seq'],[round(data[t]['cal'],3) for t in ['event','gray','geo','both','exact']],flush=True)
        write(dst,dict(rows=rows))
    hook.remove()
    check()
    assert len(rows)==48
    avg={t:{k:float(np.mean([row[t][k] for row in rows])) for k in rows[0][t]} for t in rows[0] if isinstance(rows[0][t],dict)}
    write(dst,dict(rows=rows,avg=avg))
if __name__=='__main__':main()
