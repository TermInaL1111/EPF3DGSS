"""Single raw stream read for timing. Recreates the two existing feature caches jointly."""
from pathlib import Path
import time,json,hashlib,cv2,numpy as np,torch,h5py
from scene_external_data import CACHE,TARGET,TUM,REPLICA
from scripts import replica_shared_1215 as rep
from dsec_data import camera_matrix,indexed_lower_bound,resize_intrinsics
from event_dvlt import voxelize
from scene_counts import ROOT
from scripts.geometry_dev_1216 import read,digest,write
DOC=ROOT/'md/nextplan/1217_transfer'
def metadata(name):
    # Only the published times, intrinsic calibration and interval indices are needed.
    if name in REPLICA:return rep.inputs(name)
    t=read(ROOT/'results/tumvie/five_sequences'/(name+'.json'))['timestamps_us'][:28]
    return np.array(t)
def raw_input(name,meta,return_events=False):
    vox=[];counts=[];pairs=[];packets=[]
    def push(x):
        vox.append(voxelize(x.T))
        counts.append(len(x))
    if name in REPLICA:
        info,parts,knots=meta
        raw=np.load(info['source_file'],mmap_mode='r')
        (w,h),k=rep.calibration(info)
        for j,r in enumerate(parts):
            e=np.ascontiguousarray(raw[int(r['start_index']):int(r['stop_exclusive'])],dtype=np.float32)
            x,y,t,p=e.T
            z=np.bincount(x.astype(int)+w*y.astype(int)+(p<=0)*w*h,minlength=2*w*h)
            pairs.append(cv2.resize(z.reshape(2,h,w).transpose(1,2,0).astype(np.float32),(640,480),interpolation=cv2.INTER_AREA).transpose(2,0,1))
            u=e.astype(np.float64)
            u[:,0]=(u[:,0]+.5)*640/w
            u[:,1]=(u[:,1]+.5)*480/h
            idx=np.searchsorted(t,np.float32(knots[j:j+2].mean()))
            push(u[:idx] if not j else np.concatenate([prev,u[:idx]]))
            prev=u[idx:]
            if return_events:packets.append(u)
        push(prev)
        k=resize_intrinsics(k,(w,h),(504,378))
    else:
        t=meta
        root=Path('/data/userwj/datasets/TUM-VIE')
        cal='A' if name in TUM[:2] else 'B'
        cam=read(root/f'camera-calibration{cal}.json')['value0']
        lens=cam['intrinsics'][2]['intrinsics']
        k=camera_matrix([lens[key] for key in ('fx','fy','cx','cy')])
        d=np.array([lens[f'k{j}'] for j in range(1,5)],dtype=np.float32)
        size=tuple(cam['resolution'][2])
        proj=cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k,d,size,np.eye(3),balance=.5).astype(np.float32)
        with h5py.File(root/name/(name+'-events_left.h5')) as stream:
            e=stream['events']; ms=stream['ms_to_idx'][:]
            lo,hi=[indexed_lower_bound(e['t'],ms,int(v)) for v in (t[0]-5000,t[27]+5000)]
            seconds=e['t'][lo:hi].astype(np.float32)/1e6
            edges=np.searchsorted(seconds,(t/1e6).astype(np.float32))
            for j,(a,b) in enumerate(zip(edges,edges[1:])):
                sl=slice(lo+a,lo+b)
                raw=np.column_stack((e['x'][sl],e['y'][sl],seconds[a:b],e['p'][sl].astype(np.float32)*2-1))
                xy=cv2.fisheye.undistortPoints(raw[:,None,:2].copy(),k,d,P=proj)[:,0]
                xy=(xy.astype(float)+.5)*(np.array([640,480])/size)-.5
                u=np.column_stack((xy,raw[:,2:]))
                push(u)
                if return_events:packets.append(u)
                if j==0:continue
                x,y=xy.T
                valid=(x>=0)&(x<640)&(y>=0)&(y<480)
                idx=x[valid].astype(int)+640*y[valid].astype(int)+(raw[valid,3]<=0)*307200
                pairs.append(np.bincount(idx,minlength=614400).reshape(2,480,640).astype(np.float32))
        k=resize_intrinsics(proj,size,(504,378))
    return torch.stack(vox),torch.from_numpy(np.stack(pairs)),torch.tensor(k,dtype=torch.float32),counts,packets

def check(name,inputs):
    v,ct,k,c,_=inputs
    with np.load(CACHE/(name+'.npz')) as z:
        assert torch.equal(v,torch.from_numpy(z['vox']))
        np.testing.assert_array_equal(k.numpy(),z['k'].astype(np.float32))
        assert c==z['counts'].tolist()
    assert torch.equal(ct,torch.from_numpy(np.load(TARGET/(name+'.npy'))))
if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data={}
    for s in REPLICA+TUM:
        meta=metadata(s)
        start=time.perf_counter()
        x=raw_input(s,meta)
        sec=time.perf_counter()-start
        check(s,x)
        data[s]=dict(seconds=sec,events=sum(x[3]))
        print(s,data[s])
        write(DOC/'precheck.json',data)
