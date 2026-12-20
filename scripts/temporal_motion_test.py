"""Do motion predictions respond to temporal order? Matched native validation, exploratory."""
from temporal_train import *
from temporal_epf import se3
from scipy.spatial.transform import Rotation

def difference(u,v,scale):
    rel=torch.linalg.solve(u.double(),v.double())
    angle=Rotation.from_matrix(rel[:,:3,:3].cpu().numpy()).magnitude()
    return [float(np.degrees(angle).mean()),float(rel[:,:3,3].norm(dim=-1).mean()*scale*100)]

@torch.inference_mode()
def main(gpu):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.68)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    m.requires_grad_(False).eval()
    cp=EXPERIMENT/'formal'/arm/'step_020000.pt'
    head=digest(cp)
    assert read(NOTE/'selection.json')['results'][arm]['head']==head
    st=torch.load(cp,map_location='cpu',weights_only=True)
    assert st['config']==cfg and st['step']==STEPS
    m.load_state_dict(st['decoder'])
    out=NOTE/(arm+'_motion.json')
    rows=read(PLAN)['native']
    report=dict(head=head,program=digest(Path(__file__)),rows=[])
    for item,batch in zip(rows,DataLoader(StreamViews(rows,False),batch_size=None,num_workers=2),strict=True):
        v,x,ct,k,y=unpack(batch,item)
        feat,d,c,p=frozen_geometry(net,v)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            taps=torch.cat([layer(u) for layer,u in zip(m.tap,feat,strict=True)],-1)
            prior=taps.transpose(1,2).reshape(8,96,27,36)
        def run(extra,kind='full'):return m.motion(v,extra,d,c,p,k,prior,kind)
        orig=run(x)
        track=y['track']
        def length(a):return a[:,:3,3].diff(dim=0).norm(dim=-1).sum()
        scale=length(track[::2])/length(orig['poses']).clamp_min(.0001)
        ref=queries(dict(fitted_c2w=track[None,::2],metric_scale=1.))
        record=dict(seq=item[0],frame=item[1],base=difference(ref,track[1::2],1.))
        for mode,result in [('full',orig),('reverse',run(x,'reverse')),('roll3',run(x.roll(3,0))),('empty',run(x*0))]:
            adjustment=se3(result['twist'])
            correction=difference(se3(orig['twist']),adjustment,scale)
            # Label endpoints and path length only for measuring local interpolation fidelity.
            adjustment[:,:3,3]*=scale
            record[mode]=dict(anchor=difference(orig['poses'],result['poses'],scale),
                    midpoint=difference(orig['mid'],result['mid'],scale),
                    correction=correction,local_error=difference(ref@adjustment,track[1::2],1.),
                    depth_relative=float(((orig['depth']-result['depth']).abs()/d.clamp_min(.001)).mean()),
                    appearance=float((orig['residual']-result['residual']).abs().mean()))
        report['rows'].append(record)
    check()
    report['base']=np.mean([r['base'] for r in report['rows']],axis=0).tolist()
    for mode in ['full','reverse','roll3','empty']:
        report[mode]={k:np.mean([r[mode][k] for r in report['rows']],axis=0).tolist() for k in record[mode]}
        print(arm,mode,report[mode])
    write(out,report)
if __name__=='__main__':main(int(sys.argv[1]))
