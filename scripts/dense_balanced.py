"""Control with disjoint time windows, equal length except at endpoints. Same GS decoder inputs."""
from pathlib import Path
import sys
tag='balanced_replica_1220'

def maps(gpu):
    import dense_replica_maps as job
    from scripts import replica_shared_1215 as rep
    import numpy as np, torch, hashlib
    original=job.frozen_geometry
    counts={}
    def partition(s):
        info,parts,t=rep.inputs(s)
        (w,h),_=rep.calibration(info)
        raw=np.load(info['source_file'],mmap_mode='r')
        blocks=[]
        counts[s]=[]
        def append(b):
            x,y,ts,p=b.astype(np.float64).T
            assert len(ts)>1 and np.all(np.diff(ts)>=0)
            blocks.append(rep.voxelize(((x+.5)*640/w,(y+.5)*480/h,ts,p)))
            counts[s].append(len(b))
        for j,r in enumerate(parts):
            lo,hi=int(r['start_index']),int(r['stop_exclusive'])
            if j:assert lo==int(parts[j-1]['stop_exclusive'])
            b=np.ascontiguousarray(raw[lo:hi],dtype=np.float32)
            assert hashlib.sha256(b).hexdigest()==r['sha256_xytimep_f32']
            i,k=np.searchsorted(b[:,2],np.float32([t[j]+.025,t[j]+.075]))
            append(np.concatenate([prev,b[:i]]) if j else b[:i])
            append(b[i:k])
            prev=b[k:]
        append(prev)
        assert len(blocks)==99 and sum(counts[s])==info['delivered']
        return torch.stack(blocks).cuda()
    scenes=iter(job.SCENES[gpu::2])
    def geometry(net,_):
        return original(net,partition(next(scenes)))
    job.frozen_geometry=geometry
    job.EXPERIMENT=job.EXPERIMENT/'balanced'
    job.main(gpu)
    job.write(job.NOTE.parent/'1220_dense'/f'balanced_counts{gpu}.json',
              dict(code=job.digest(Path(__file__)),counts=counts))

def render(gpu):
    import dense_replica_render as job
    job.BASE=job.BASE.parent/'balanced'/'dense_maps'
    job.OUT=job.ROOT/'results'/tag
    job.run(gpu)

def score():
    import dense_replica_score as job
    job.SAVE=job.ROOT/'results'/tag
    job.NOTE=job.NOTE.parent/'1220_balanced'
    job.NOTE.mkdir(exist_ok=True)
    job.main()

if __name__=='__main__':
    if sys.argv[1]=='score':score()
    elif sys.argv[1]=='maps':maps(int(sys.argv[2]))
    elif sys.argv[1]=='render':render(int(sys.argv[2]))
    else:raise ValueError(sys.argv)
