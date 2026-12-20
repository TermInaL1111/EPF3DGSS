"""Audit that the only extra samples are a regrouping of the previously delivered events."""
from pathlib import Path
import time,hashlib
import torch,cv2,numpy as np
from transfer_stream import raw_input,metadata,check,REPLICA,TUM,CACHE,TARGET,voxelize,ROOT,digest,read,write
from scripts import replica_shared_1215 as rep

EXTRA=Path.home()/'.cache/epf_temporal_1220'
NOTE=ROOT/'md/nextplan/1220_temporal'
AUDIT=NOTE/'input_audit.json'

def midpoint(s):
    meta=metadata(s)
    start=time.perf_counter()
    raw=raw_input(s,meta,return_events=True)
    v,ct,k,n,packets=raw
    if s in REPLICA:
        _,parts,t=meta
        assert [int(r['count']) for r in parts]==[len(x) for x in packets]
    else:
        t=meta[1:]/1e6
        assert [len(x) for x in packets]==n
        packets=packets[1:]
    samples=[]
    totals=[]
    for i,u in enumerate(packets):
        mid=(t[i]+t[i+1])/2
        lo,hi=np.searchsorted(u[:,2],np.float32([mid-.02,mid]))
        assert 0<=lo<=hi<=len(u) and mid<t[i+1]<=t[-1]
        samples.append(voxelize(u[lo:hi].T))
        totals.append(int(hi-lo))
    x=torch.stack(samples)
    assert len(x)==len(ct) and torch.isfinite(x).all()
    elapsed=time.perf_counter()-start
    check(s,raw)
    dst=EXTRA/(s+'.npy')
    if dst.exists():np.testing.assert_array_equal(np.load(dst),x.numpy())
    else:
        tmp=dst.with_suffix('.tmp.npy')
        np.save(tmp,x.numpy())
        tmp.replace(dst)
    return dict(inputs=digest(CACHE/(s+'.npz')),intervals=digest(TARGET/(s+'.npy')),extra=digest(dst),
                events=sum(n),mid_counts=totals,end_seconds=float(t[-1]),seconds=elapsed)

def stream(s):
    meta=read(AUDIT)
    assert meta['code']==digest(Path(__file__))
    audit=meta['scenes'][s]
    f=CACHE/(s+'.npz')
    ct=TARGET/(s+'.npy')
    x=EXTRA/(s+'.npy')
    for key,file in zip(('inputs','intervals','extra'),(f,ct,x)):
        assert digest(file)==audit[key]
    with np.load(f) as data:
        v=torch.from_numpy(data['vox'])
        k=torch.from_numpy(data['k']).float()
    return [a.cuda() for a in (v,torch.from_numpy(np.load(x)),torch.from_numpy(np.load(ct)),k)]

def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    EXTRA.mkdir(parents=True,exist_ok=True)
    code=digest(Path(__file__))
    meta=read(AUDIT) if AUDIT.exists() else dict(code=code,scenes={})
    assert meta['code']==code
    for s in REPLICA+TUM:
        if s in meta['scenes']:continue
        r=midpoint(s)
        meta['scenes'][s]=r
        write(AUDIT,meta)
        print(s,r['events'],sum(r['mid_counts']),round(r['seconds'],2))
if __name__=='__main__':main()
