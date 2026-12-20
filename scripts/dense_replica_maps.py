"""One 99-packet geometry pass. Decode only the original 50 sources."""
from temporal_train import *
from temporal_inputs import stream
from inc_official_replay import SCENES, METHODS
from scene_voxels import SceneDecoder

@torch.inference_mode()
def main(gpu):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.89)
    net,heads,check,cfg=init_all(['sharp'])
    heads['graph_20k']=SceneDecoder(graph=True).cuda()
    paths={'sharp':SHARP,'graph_20k':PARENT}
    for name,m in heads.items():
        m.load_state_dict(torch.load(paths[name],weights_only=True,map_location='cpu')['decoder'])
        m.eval().requires_grad_(False)
    for s in SCENES[gpu::2]:
        v,x,ct,k=stream(s)
        assert len(v)==50 and len(x)==49
        allv=v.new_empty((99,*v.shape[1:]))
        allv[::2]=v
        allv[1::2]=x
        feat,d,c,p=frozen_geometry(net,allv)
        print('geometry',s,p.shape,torch.cuda.max_memory_allocated())
        assert len(p)==99
        for name,m in heads.items():
            prev=read(ROOT/'results'/METHODS[name]/s/name/'result.json')
            assert digest(paths[name])==prev['audit']['head']
            pred=m([u[::2].contiguous() for u in feat],v,ct,d[::2].contiguous(),c[::2].contiguous(),p[::2].contiguous(),k)
            data={key:pred[key][0].float().contiguous().cpu() for key in CLOUD}
            out=EXPERIMENT/'dense_maps'/s/(name+'.pt')
            out.parent.mkdir(exist_ok=True,parents=True)
            torch.save(dict(poses=p.cpu(),cloud=data,head=digest(paths[name]),frames=prev['frames'],program=digest(Path(__file__))),out)
            print(name,s,len(data['gray']))
            del pred
        del feat,d,c,p
    check()
if __name__=='__main__':main(int(sys.argv[1]))
