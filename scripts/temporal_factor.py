"""Follow-up 2x2 source pose/depth intervention. Retain identical frozen endpoint weights."""
from temporal_diagnose import *

@torch.inference_mode()
def run(gpu):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    m.requires_grad_(False).eval()
    path=EXPERIMENT/'formal'/arm/'step_020000.pt'
    head=digest(path)
    post=read(NOTE/(arm+'_posthoc.json'))
    assert head==post['checkpoint'] and len(post['scenes'])==10
    st=torch.load(path,map_location='cpu',weights_only=True)
    assert st['config']==cfg and st['step']==20000
    m.load_state_dict(st['decoder'])
    report=dict(checkpoint=head,program=digest(Path(__file__)),scenes={})
    for s in REPLICA+TUM:
        v,x,ct,k=stream(s)
        geo=frozen_geometry(net,v)
        old=read(OUT/s/arm/'result.json')
        with np.load(EXTERNAL/(s+'.npz')) as f:data={key:f[key] for key in f.files if key!='vox'}
        vals={key:post['scenes'][s][key]['cal'] for key in ('full','fixed')}
        for name,layer in [('pose_only',m.motion.depth),('depth_only',m.motion.anchor)]:
            handle=layer.register_forward_hook(lambda mod,args,y:torch.zeros_like(y))
            try:pred=m(geo,v,x,ct,k)
            finally:handle.remove()
            p=pred['poses']
            if name=='depth_only':torch.testing.assert_close(p,geo[-1],atol=.00001,rtol=.00001)
            else:torch.testing.assert_close(pred['depth'],geo[1])
            cloud={key:pred[key].float() for key in rep.MAP_KEYS}
            if s in REPLICA:imgs,gt,_=replica_score(cloud,p,s,old)
            else:
                scale,r,b,_=similarity(p.cpu().double().numpy(),data['ref'])
                q=query_in_method_frame(data['queries'],r,b,scale)
                imgs=render(tuple(cloud[key][0] for key in CLOUD),dict(packed=False,eps2d=.25),q,data['outK'],640,480)
                gt=torch.from_numpy(data['targets']).float().cuda()/255
            vals[name]=assess(imgs,gt)['cal']
            del pred,cloud
        report['scenes'][s]=vals
        print(arm,s,vals)
    check()
    write(NOTE/(arm+'_factor.json'),report)
if __name__=='__main__':run(int(sys.argv[1]))
