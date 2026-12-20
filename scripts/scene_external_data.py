"""Use only events already delivered to the archived cross-domain baselines."""
from pathlib import Path
import cv2,hashlib,h5py,numpy as np,torch
from scripts.transfer_1216 import CACHE,TUM,REPLICA,rep,read,digest
from dsec_data import camera_matrix,indexed_lower_bound
from event_dvlt import voxelize
from scene_counts import COUNTS,NOTES
TARGET=COUNTS/'external'

def build(name):
    dest=TARGET/(name+'.npy')
    orig=CACHE/(name+'.npz')
    inp=np.load(orig)
    assert digest(orig)==read(Path('results/transfer_1216')/name/'ta12/result.json')['audit']['inputs']
    out=[]
    if name in REPLICA:
        info,parts,_=rep.inputs(name)
        raw=np.load(info['source_file'],mmap_mode='r')
        w,h=info['intrinsics']['W'],info['intrinsics']['H']
        for r in parts:
            a=np.ascontiguousarray(raw[int(r['start_index']):int(r['stop_exclusive'])],dtype=np.float32)
            assert hashlib.sha256(a).hexdigest()==r['sha256_xytimep_f32']
            x,y,t,p=a.T
            z=np.bincount(x.astype(int)+w*y.astype(int)+(p<=0)*w*h,minlength=2*w*h)
            out.append(cv2.resize(z.reshape(2,h,w).transpose(1,2,0).astype(np.float32),(640,480),interpolation=cv2.INTER_AREA).transpose(2,0,1))
    else:
        root=Path('/data/userwj/datasets/TUM-VIE')
        cal=read(Path('results/tumvie/five_sequence_trajectory_audit_1204.json'))['scenes'][name]['calibration']
        cam=read(root/f'camera-calibration{cal}.json')['value0']
        lens=cam['intrinsics'][2]['intrinsics']
        k=camera_matrix([lens[key] for key in ('fx','fy','cx','cy')])
        d=np.array([lens[f'k{j}'] for j in range(1,5)],dtype=np.float32)
        size=tuple(cam['resolution'][2])
        proj=cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k,d,size,np.eye(3),balance=.5).astype(np.float32)
        vox=inp['vox']
        t=inp['times']
        with h5py.File(root/name/(name+'-events_left.h5')) as stream:
            e=stream['events']; ms=stream['ms_to_idx'][:]
            lo,hi=[indexed_lower_bound(e['t'],ms,int(v)) for v in (t[0]-5000,t[27]+5000)]
            seconds=e['t'][lo:hi].astype(np.float32)/1e6
            edges=np.searchsorted(seconds,(t[:28]/1e6).astype(np.float32))
            for j,(a,b) in enumerate(zip(edges,edges[1:])):
                sl=slice(lo+a,lo+b)
                raw=np.column_stack((e['x'][sl],e['y'][sl],seconds[a:b],e['p'][sl].astype(np.float32)*2-1))
                xy=cv2.fisheye.undistortPoints(raw[:,None,:2].copy(),k,d,P=proj)[:,0]
                xy=(xy.astype(float)+.5)*(np.array([640,480])/size)-.5
                np.testing.assert_array_equal(voxelize(np.column_stack((xy,raw[:,2:])).T).numpy(),vox[j])
                if j==0:continue  # first packet defines endpoint 0, already read by the geometry network
                x,y=xy.T
                valid=(x>=0)&(x<640)&(y>=0)&(y<480)
                idx=x[valid].astype(int)+640*y[valid].astype(int)+(raw[valid,3]<=0)*307200
                out.append(np.bincount(idx,minlength=614400).reshape(2,480,640).astype(np.float32))
    assert len(out)==len(inp['frames'])-1
    np.save(dest,np.stack(out))
    print(name,len(out),digest(dest))
if __name__=='__main__':
    TARGET.mkdir(exist_ok=True,parents=True)
    for name in REPLICA+TUM:build(name)
