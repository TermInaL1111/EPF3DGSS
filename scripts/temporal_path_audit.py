"""Reverse the new patch and texture routes separately. No parameter updates."""
from temporal_train import *
from transfer_pose_test import quality
from temporal_motion_test import difference
import statistics

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    arm='ordered'
    net,m,check,cfg=setup(arm)
    path=EXPERIMENT/'formal'/arm/'step_020000.pt'
    sha=digest(path)
    assert read(NOTE/'selection.json')['results'][arm]['head']==sha
    st=torch.load(path,map_location='cpu',weights_only=True)
    assert st['step']==20000 and st['config']==cfg
    m.load_state_dict(st['decoder'])
    m.requires_grad_(False).eval()
    lp=PerceptualMetrics('cuda')
    plan=read(PLAN)['native']
    out=NOTE/'ordered_path_audit.json'
    report=dict(program=digest(Path(__file__)),head=sha,rows=[])
    for item,batch in zip(plan,DataLoader(StreamViews(plan,False),batch_size=None,num_workers=2,pin_memory=True),strict=True):
        v,x,ct,k,y=unpack(batch,item)
        geo=frozen_geometry(net,v)
        full=m(geo,v,x,ct,k)
        orig=full['mid']
        def length(p):return p[:,:3,3].diff(dim=0).norm(dim=-1).sum()
        scale=length(y['track'][::2])/length(full['poses']).clamp_min(1e-6)
        row=dict(scene=item[0],frame=item[1],scores={})
        inv=m.motion.te(torch.cat([v,x]).flip(1))
        for mode in ('full','patch_reverse','texture_reverse','both_reverse'):
            def swap(layer,args,outputs):
                patch=inv[0] if mode in ['patch_reverse','both_reverse'] else outputs[0]
                texture=inv[1] if mode in ['texture_reverse','both_reverse'] else outputs[1]
                return patch,texture
            handle=m.motion.te.register_forward_hook(swap)
            try:pred=full if mode=='full' else m(geo,v,x,ct,k)
            finally:handle.remove()
            z,_,_=project(pred,pred['mid'],y['ks'].expand(7,3,3))
            score=quality(z,y['interior'],lp)
            rot,cm=difference(orig,pred['mid'],scale)
            score.update(mid_deg=rot,mid_cm=cm,src=assess(pred['source'],y['src'])['cal'])
            row['scores'][mode]=score
            del pred
        report['rows'].append(row)
        if len(report['rows'])%8==0:print(len(report['rows']))
    check()
    report['summary']={mode:{k:statistics.mean(r['scores'][mode][k] for r in report['rows']) for k in score}
                       for mode in row['scores']}
    write(out,report)
    print(report['summary'])
if __name__=='__main__':main()
