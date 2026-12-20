"""Frozen head transfer on Replica and TUM-VIE. No optimization."""
from pathlib import Path
import json,sys,hashlib,tarfile,time
import cv2,h5py,numpy as np,torch
import scripts.replica_shared_1215 as rep
from scripts.geometry_dev_1216 import posescore,BASE,INDOOR,digest,read,write
from evaluate_tumvie_trajectory import extrinsic,reference_trajectory
from evaluate_inceventgs_pair import similarity,query_in_method_frame,render,score_views
from dsec_data import camera_matrix,resize_intrinsics,indexed_lower_bound
from event_dvlt import EventDVLT,voxelize,load_scene_weights
from image_metrics import PerceptualMetrics
from dvlt.metric.pose import compute_pose_metrics
cv2.setNumThreads(1)
OUT=Path('results/transfer_1216')
CACHE=Path.home()/'.cache/epf_transfer_1216'
CACHE.mkdir(exist_ok=True,parents=True)
REPLICA=['room0','room2','office0','office2','office3']
TUM=['mocap-'+s for s in ('desk','desk2','1d-trans','3d-trans','6dof')]
def prepare(name):
    if name in REPLICA:
        info,parts,knots=rep.inputs(name)
        v,audit=rep.build_voxels(info,parts,knots)
        assert audit['voxel_sha256']==read(rep.RESULTS/name/'audit.json')['voxel_sha256']
        frames,ref,*_=rep.evidence(info,knots)
        size,k=rep.calibration(info)
        return dict(vox=v.numpy(),ref=ref,frames=frames,k=resize_intrinsics(k,size,(504,378)),counts=audit['packet_counts'])
    root=Path('/data/userwj/datasets/TUM-VIE')
    track=read(Path('results/tumvie/five_sequences')/(name+'.json'))
    cfg=read(Path('results/tumvie/five_sequence_trajectory_audit_1204.json'))['scenes'][name]
    cal=cfg['calibration']
    cam=read(root/f'camera-calibration{cal}.json')['value0']
    marker=extrinsic(read(root/f'mocap-imu-calibration{cal}.json')['value0']['T_imu_marker'])
    frames=track['frames']
    assert frames==cfg['frames']==list(range(frames[0],frames[0]+40))
    t=np.asarray(track['timestamps_us'])
    ids=frames[30::3]
    def lens(i):
        d=cam['intrinsics'][i]['intrinsics']
        return camera_matrix([d[k] for k in ('fx','fy','cx','cy')]),np.array([d[f'k{j}'] for j in range(1,5)]),tuple(cam['resolution'][i])
    K,D,size=lens(0)
    maps=cv2.fisheye.initUndistortRectifyMap(K,D,np.eye(3),K,size,cv2.CV_32FC1)
    outK=resize_intrinsics(K,size,(640,480))
    outK[:2,2]+=.5
    images={}
    files={f'left_images/{i:05}.jpg':i for i in ids}
    with tarfile.open(root/name/(name+'-vi_gt_data.tar.gz'),'r|gz') as ar:
        for f in ar:
            if f.name in files:
                img=cv2.imdecode(np.frombuffer(ar.extractfile(f).read(),np.uint8),0)
                img=cv2.remap(img,*maps,cv2.INTER_LINEAR)
                img=cv2.imdecode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,100])[1],0)
                images[files[f.name]]=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)
            elif f.name=='mocap_data.txt': mocap=np.loadtxt(ar.extractfile(f))
            elif f.name=='left_images/image_timestamps_left.txt': np.testing.assert_array_equal(t,np.loadtxt(ar.extractfile(f))[frames])
    ev,vis=[extrinsic(cam['T_imu_cam'][i]) for i in (2,0)]
    ref=reference_trajectory(mocap,t,marker,ev)
    np.testing.assert_allclose(ref,track['pose_reference'],atol=1e-7)
    q=np.linalg.solve(ref[0],ref[30::3]@np.linalg.solve(ev,vis))
    np.testing.assert_allclose(ref[0]@q,reference_trajectory(mocap,t[30::3],marker,vis),atol=1e-5)
    audit=None
    if name in TUM[:2]:
        tag=name[6:]
        proto=read(Path('results/tumvie')/(tag+'_common_query_protocol.json'))
        audit=read(BASE/f'inceventgs/tumvie_{tag}_common/upstream_fit_audit.json')
        assert proto['fit_frames']==frames[:28]
        np.testing.assert_allclose(outK,proto['visual_raster_projection'])
        for i,r,p in zip(ids,proto['targets'],q,strict=True):
            assert i==r['frame'] and hashlib.sha256(images[i]).hexdigest()==r['target_gray_u8_sha256']
            np.testing.assert_allclose(p,r['visual_c2w_in_first_event'])
    k,d,size=lens(2)
    d=d.astype(np.float32)
    proj=cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k,d,size,np.eye(3),balance=.5).astype(np.float32)
    vols=[];counts=[]
    with h5py.File(root/name/(name+'-events_left.h5')) as stream:
        e=stream['events']; ms=stream['ms_to_idx'][:]
        lo,hi=[indexed_lower_bound(e['t'],ms,int(v)) for v in (t[0]-5000,t[27]+5000)]
        seconds=e['t'][lo:hi].astype(np.float32)/1e6
        edges=np.searchsorted(seconds,(t[:28]/1e6).astype(np.float32))
        assert 0<edges[0]<edges[-1]<len(seconds)
        for j,(a,b) in enumerate(zip(edges,edges[1:])):
            sl=slice(lo+a,lo+b)
            raw=np.column_stack((e['x'][sl],e['y'][sl],seconds[a:b],e['p'][sl].astype(np.float32)*2-1))
            if audit: assert hashlib.sha256(raw).hexdigest()==audit['packets'][j]['sha256']
            xy=cv2.fisheye.undistortPoints(raw[:,None,:2].copy(),k,d,P=proj)[:,0]
            xy=(xy.astype(float)+.5)*(np.array([640,480])/size)-.5
            vols.append(voxelize(np.column_stack((xy,raw[:,2:])).T))
            counts.append(len(raw))
    return dict(vox=torch.stack(vols).numpy(),k=resize_intrinsics(proj,size,(504,378)),ref=np.linalg.solve(ref[0],ref[1:28]),
                frames=frames[1:28],targets=np.stack([images[i] for i in ids]),queries=q,outK=outK,ids=ids,counts=counts,times=t)
def cache(name):
    dest=CACHE/(name+'.npz')
    if not dest.exists():
        data=prepare(name)
        assert np.isfinite(data['vox']).all() and min(data['counts'])>0
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,**data)
        tmp.replace(dest)
    print(name,digest(dest))
if sys.argv[1]=='prep':
    for n in (TUM if sys.argv[2]=='1' else REPLICA):cache(n)
    sys.exit()

@torch.inference_mode()
def main(shard):
    OUT.mkdir(parents=True,exist_ok=True)
    ids=read(Path('results/geometry_dev_1216/meta0.json'))['ids']
    paths=dict(drive=BASE/'eventscape_realm_20k/geometry/latest.pt',ta12=INDOOR/'step_012000.pt',ta20=INDOOR/'step_020000.pt')
    head=digest(rep.WEIGHTS)
    assert head==read(rep.RESULTS/'room0/audit.json')['weights_sha256']
    torch.cuda.set_per_process_memory_fraction(.55)
    torch.manual_seed(42)
    model=EventDVLT(Path('/data/userwj/checkpoints/epf')).cuda().eval()
    checkpoint=torch.load(rep.WEIGHTS,map_location='cpu',weights_only=True)
    steps,f3=load_scene_weights(model,checkpoint)
    assert steps==16 and not f3
    model.eval().requires_grad_(False)
    first=[]
    def capture(module,args):
        first.append(args[3][0].detach().clone())
    model.gs_head.coarse_feedback.register_forward_pre_hook(capture)
    state={}
    for m,p in paths.items():
        assert digest(p)==ids[m]
        state[m]=torch.load(p,map_location='cpu',weights_only=True)['model']
        assert state[m].keys()==state['drive'].keys()
    assert all(torch.equal(checkpoint['model'][k],v) for k,v in state['drive'].items())
    code=digest(Path(__file__))
    for name in (TUM if shard else REPLICA):
        path=CACHE/(name+'.npz')
        data=dict(np.load(path))
        sha=digest(path)
        v=torch.from_numpy(data['vox'])[None].cuda()
        n=v.shape[1]
        k=torch.from_numpy(data['k']).float().cuda().expand(1,n,3,3)
        field=v.new_zeros((1,n,32,96,128))
        for m,weights in state.items():
            dest=OUT/name/m
            dest.mkdir(exist_ok=True,parents=True)
            audit=dict(script=code,head=head,geometry=ids[m],inputs=sha)
            result=dest/'result.json'
            if result.exists():
                assert read(result)['audit']==audit
                continue
            assert not model.load_state_dict(weights,strict=False).unexpected_keys
            torch.manual_seed(42)
            torch.cuda.synchronize()
            t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(v,field,steps=steps,source_cameras=(k,None),return_geometry=True,image_size=(378,504))
            poses=pred['fitted_c2w'][0].float()
            poses=torch.linalg.solve(poses[:1],poses)
            poses[:,:3,3]*=pred['metric_scale']
            cloud={key:pred[key].float() for key in rep.MAP_KEYS}
            del pred
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            poses=poses.cpu()
            ref=data['ref']
            if not shard:
                info,_,knots=rep.inputs(name)
                report=rep.evaluate(cloud,poses,knots,info,dest,{})
                est=poses[1:].double().numpy()
                ref=ref[1:]
                ref_ate=report['trajectory']['ate_cm']
                assert report['frames']==data['frames'].tolist()
            else:
                est=poses.double().numpy()
                scale,r,b,errors=similarity(est,ref)
                ref_ate=100*np.sqrt(np.mean(errors**2))
                q=query_in_method_frame(data['queries'],r,b,scale)
                imgs=render(tuple(cloud[key][0] for key in ('centers','quats','scales','opacity','gray')),
                            dict(packed=False,eps2d=.25),q,data['outK'],640,480)
                rows,scores,brightness,_=score_views(imgs,torch.from_numpy(data['targets']).cuda(),PerceptualMetrics('cuda'))
                np.savez_compressed(dest/'views.npz',pred=imgs.cpu().numpy(),gt=data['targets'])
                report=dict(rows=rows,scores=scores,brightness=brightness,query=q.tolist(),targets=data['ids'].tolist(),frames=data['frames'].tolist())
            del cloud
            assert len(first)==1
            raw=first.pop().double().cpu().numpy()
            if not shard: raw=raw[1:]
            before=posescore(raw,ref)
            report.update(before_feedback=before,raw_pose=raw.tolist())
            ps=posescore(est,ref)
            ate=100*np.sqrt(np.mean(ps['ate2']))
            np.testing.assert_allclose(ate,ref_ate,atol=1e-5)
            auc=float(compute_pose_metrics(torch.from_numpy(est),torch.from_numpy(ref),thresholds=(20,))['Auc_20'])
            report.update(audit=audit,map_s=elapsed,counts=data['counts'].tolist(),ref=ref.tolist(),est=est.tolist(),pose=ps,
                          ate_cm=ate,rpet_cm=100*np.sqrt(np.mean(ps['rpet2'])),rper_deg=np.sqrt(np.mean(ps['rper2'])),auc20=auc)
            write(result,report)
            print(name,m,ate,report['scores']['direct']['psnr'],elapsed,flush=True)
if __name__=='__main__':main(int(sys.argv[2]))
