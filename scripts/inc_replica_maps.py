"""Export frozen EPF clouds and predicted control poses for upstream Replica evaluation."""
from temporal_train import *
from temporal_inputs import REPLICA,stream
from inc_official_replay import METHODS
CACHE_PATH=EXPERIMENT/'inc_render'
@torch.inference_mode()
def main(gpu):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.8)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    path=EXPERIMENT/'formal'/arm/'step_020000.pt'
    st=torch.load(path,weights_only=True,map_location='cpu')
    assert st['config']==cfg and st['step']==20000
    m.load_state_dict(st['decoder'])
    m.requires_grad_(False).eval()
    if gpu:
        old=TransferDecoder('sharp')
        oldpath=SHARP
        oldname='sharp'
    else:
        from scene_voxels import SceneDecoder
        old=SceneDecoder(graph=True)
        oldpath=PARENT
        oldname='graph_20k'
    old.load_state_dict(torch.load(oldpath,weights_only=True,map_location='cpu')['decoder'])
    old.cuda().eval().requires_grad_(False)
    for s in REPLICA:
        v,x,ct,k=stream(s)
        geo=frozen_geometry(net,v)
        feat,d,c,p=geo
        for name,model,file in [(arm,m,path),(oldname,old,oldpath)]:
            out=CACHE_PATH/s/(name+'.pt')
            out.parent.mkdir(exist_ok=True,parents=True)
            prev=read(ROOT/'results'/METHODS[name]/s/name/'result.json')
            assert digest(file)==prev['audit']['head']
            pred=model(geo,v,x,ct,k) if name==arm else model(feat,v,ct,d,c,p,k)
            poses=pred.get('poses',p).cpu()
            np.testing.assert_allclose(poses.numpy(),prev['predicted_c2w'],atol=1e-5,rtol=1e-5)
            assert pred['centers'].shape[1]==prev['gaussians']
            data={key:pred[key][0].float().contiguous().cpu() for key in CLOUD}
            torch.save(dict(poses=poses,cloud=data,head=digest(file),frames=prev['frames']),out)
            print(name,s,len(data['gray']))
    check()
if __name__=='__main__':main(int(sys.argv[1]))
