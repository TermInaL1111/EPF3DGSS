"""Post-hoc query-only intervention. Each map is built once, before evaluating any camera."""
from temporal_train import (ARMS,NOTE,DOC,EXPERIMENT,SHARP,PLAN,StreamViews,unpack,setup,read,write,
                             digest,DataLoader,frozen_geometry,project,PerceptualMetrics,TransferDecoder)
from temporal_epf import se3
from transfer_midpoint import mid,variants_q,corrections,quality
from transfer_oracle import truth
from transfer_pose_project import splat
from pathlib import Path
import sys,cv2,torch,statistics

def length(p):
    return p[:,:3,3].diff(dim=0).norm(dim=-1).sum()

def transfer(p,delta,new_p):
    r=delta.clone()
    r[:,:3,3]*=length(new_p)/length(p).clamp_min(1.e-6)
    return r

@torch.inference_mode()
def main(gpu):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.72)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    cp=EXPERIMENT/'formal'/arm/'step_020000.pt'
    sha=digest(cp)
    assert sha==read(NOTE/'selection.json')['results'][arm]['head']
    st=torch.load(cp,map_location='cpu',weights_only=True)
    assert st['config']==cfg and st['step']==20000
    m.load_state_dict(st['decoder'])
    m.requires_grad_(False).eval()
    old=TransferDecoder('sharp')
    old.load_state_dict(torch.load(SHARP,map_location='cpu',weights_only=True)['decoder'])
    old.cuda().requires_grad_(False).eval()
    lp=PerceptualMetrics('cuda')
    base=read(DOC/'midpoint.json')
    assert base['head']==digest(SHARP)
    dst=NOTE/(arm+'_query_audit.json')
    meta=dict(head=sha,sharp=base['head'],program=digest(Path(__file__)),plan=digest(PLAN),
              sources={p:digest(Path(__file__).parent/p) for p in ['transfer_midpoint.py','transfer_oracle.py',
                       'transfer_pose_project.py','transfer_pose_test.py','temporal_train.py']})
    report=dict(meta=meta,rows=[])
    plan=read(PLAN)['native']
    for item,batch,baseline in zip(plan,DataLoader(StreamViews(plan,False),batch_size=None,num_workers=2,pin_memory=True),
                                   base['rows'],strict=True):
        assert item[:2]==[baseline['scene'],baseline['i']]
        v,x,ct,k,y=unpack(batch,item)
        geo=frozen_geometry(net,v)
        feat,d,c,p=geo
        sharp=old(feat,v,ct,d,c,p,k)
        new=m(geo,v,x,ct,k)
        allv=v.new_empty((15,*v.shape[1:]))
        allv[::2]=v
        allv[1::2]=x
        dense=frozen_geometry(net,allv)[-1]
        anchors=new['poses']
        delta=se3(new['twist'])
        true_depth,track,_=truth(item,d)
        label=y['interior']
        row=dict(scene=item[0],frame=item[1])
        for tag,cloud,src in [('sharp',sharp,p),('endpoint',new,anchors),('gt_projection',None,track[::2])]:
            q=variants_q(src,dense,dense)
            linear=q['base']
            proposed=linear@transfer(anchors,delta,src)
            if tag=='endpoint':
                torch.testing.assert_close(proposed,new['mid'],atol=1.e-5,rtol=1.e-5)
            cams=dict(linear=linear,cubic=q['cubic'],light=proposed,dense=q['corrected'])
            if cloud is None:
                cams={'light':proposed}
            scores={}
            for key,cam in cams.items():
                if cloud is None:
                    img,_=splat(y['src'],true_depth,src,y['ks'],cam)
                else:
                    img,_,_=project(cloud,cam,y['ks'].expand(7,3,3))
                scores[key]=quality(img,label,lp)
            row[tag]=scores
        for key,ref in [('linear','base'),('dense','corrected')]:
            assert abs(row['sharp'][key]['cal']-baseline['nvs'][ref]['cal'])<.01
        report['rows'].append(row)
        write(dst,report)
        if len(report['rows'])%8==0:print(arm,len(report['rows']))
    check()
    summary={}
    for tag in ['sharp','endpoint','gt_projection']:
        summary[tag]={}
        for key in row[tag]:
            stats={k:statistics.mean(r[tag][key][k] for r in report['rows']) for k in row[tag][key]}
            if tag!='gt_projection':
                stats['wins']=sum(r[tag][key]['cal']>r[tag]['linear']['cal'] for r in report['rows'])
            summary[tag][key]=stats
    report['summary']=summary
    write(dst,report)
    print(arm,'complete')

if __name__=='__main__':main(int(sys.argv[1]))
