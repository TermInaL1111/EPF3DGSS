"""Frozen paired endpoints. Shared historical camera, quantization and exposure protocol."""
from temporal_train import *
from temporal_inputs import stream,CACHE as EXTERNAL,TARGET,REPLICA,TUM,AUDIT
from temporal_epf import se3
from transfer_diagnostics import evaluate_diagnostics
from evaluate_inceventgs_pair import similarity,query_in_method_frame,render,score_views
from scripts.geometry_dev_1216 import posescore
from scripts import replica_shared_1215 as rep
from dvlt.metric.pose import compute_pose_metrics

OUT=ROOT/'results/temporal_1220'
EVAL=['scripts/temporal_eval.py','scripts/temporal_inputs.py','scripts/transfer_stream.py',
      'scripts/transfer_diagnostics.py','scripts/transfer_1216.py','scripts/scene_external_data.py',
      'scripts/geometry_dev_1216.py','evaluate_inceventgs_pair.py','evaluate_replica_epf.py']

def pose_metrics(est,ref):
    ps=posescore(est,ref)
    return {k:float(f*np.sqrt(np.mean(ps[key]))) for k,f,key in
            [('ate_cm',100,'ate2'),('rpet_cm',100,'rpet2'),('rper_deg',1,'rper2')]}

def replica(cloud,poses,twist,meta,dest,lp):
    info,_,knots=meta
    frames,ref,query,times,paths=rep.evidence(info,knots)
    size,k=rep.calibration(info)
    k[:2,2]+=.5
    kr=torch.from_numpy(k).float().cuda()[None]
    views=rep.interpolate(poses,knots,times)
    assert np.allclose(times,.5*(knots[1:]+knots[:-1]),rtol=0,atol=1e-6)
    pred=views@se3(twist)
    gt=torch.from_numpy(np.stack([cv2.imread(str(f),0) for f in paths])).cuda()
    reports={}
    for mode,q in [('linear',views),('learned',pred)]:
        base=dest if mode=='linear' else dest/'learned'
        base.mkdir(exist_ok=True,parents=True)
        imgs,rows=[],[]
        for frame,sec,view in zip(query,times,q,strict=True):
            t=rep.clock()
            img=rep.render_replica_view(cloud,view.cuda()[None],kr,size)
            seconds=rep.clock()-t
            assert torch.isfinite(img).all()
            f=base/f'frame{frame:06}.jpg'
            rep.imageio.imwrite(f,(img.cpu().numpy()*255).astype(np.uint8))
            imgs.append(cv2.imread(str(f),0))
            rows.append(dict(frame=frame,timestamp_s=sec,render_s=seconds,query_c2w=view.tolist(),jpeg_sha256=digest(f)))
        scored,scores,brightness,_=score_views(torch.from_numpy(np.stack(imgs)).float().cuda()/255,gt,lp)
        for a,b in zip(rows,scored,strict=True):a.update(b)
        reports[mode]=dict(rows=rows,scores=scores,brightness=brightness)
    report=reports['linear']
    report.update(frames=frames,trajectory=rep.trajectory_metrics(poses.numpy(),ref),
                  predicted_c2w=poses.tolist(),learned=reports['learned'])
    return report,views.numpy(),k,gt.float()/255

def external(net,m,arm,s,head,cfg,lp):
    dest=OUT/s/arm
    dest.mkdir(exist_ok=True,parents=True)
    result=dest/'result.json'
    audit=dict(script={p:digest(ROOT/p) for p in EVAL},geometry=cfg['geometry'],head=head,
               **read(AUDIT)['scenes'][s])
    previous=read(ROOT/'results/transfer_real'/s/'sharp/result.json')
    for key in ['inputs','intervals','geometry']:assert previous['audit'][key]==audit[key]
    if result.exists():
        assert read(result)['audit']==audit
        return
    v,extra,ct,k=stream(s)
    tum=s in TUM
    assert len(v)==len(ct)+1==(27 if tum else 50)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start=rep.clock()
    geo=frozen_geometry(net,v)
    pred=m(geo,v,extra,ct,k)
    cloud={key:pred[key].float() for key in rep.MAP_KEYS}
    elapsed=rep.clock()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    assert all(torch.isfinite(x).all() for x in cloud.values())
    info_map=dict(map_peak_mib=peak,observations=pred['observations'],voxels=pred['voxels'],gaussians=pred['total'],
                  front=pred['gaussian_count'],parents=pred['parents'],splits=pred['split'],beta=float(pred['beta']),
                  rms=float(pred['rms']),support=float(pred['multi']),gain=float(pred['gain']),variance=float(pred['consistency']))
    poses=pred['poses'].cpu()
    twist=pred['twist'].cpu()
    idx=0 if tum else 1
    est=poses[idx:].double().numpy()
    np.testing.assert_allclose(geo[-1][idx:].cpu().numpy(),previous['est'],rtol=1e-4,atol=.0001)
    del geo,pred,v,extra,k,ct
    with np.load(EXTERNAL/(s+'.npz')) as inp:
        data={key:inp[key] for key in inp.files if key!='vox'}
    ref=data['ref'][idx:]
    if not tum:
        report,q,kr,gt=replica(cloud,poses,twist,rep.inputs(s),dest,lp)
        ref_ate=report['trajectory']['ate_cm']
    else:
        scale,r,b,errors=similarity(est,ref)
        ref_ate=100*np.sqrt(np.mean(errors**2))
        q=query_in_method_frame(data['queries'],r,b,scale)
        kr=data['outK']
        imgs=render(tuple(cloud[key][0] for key in CLOUD),dict(packed=False,eps2d=.25),q,kr,640,480)
        gt=torch.from_numpy(data['targets']).cuda()
        rows,scores,brightness,_=score_views(imgs,gt,lp)
        np.savez_compressed(dest/'views.npz',pred=imgs.cpu().numpy(),gt=data['targets'])
        report=dict(rows=rows,scores=scores,brightness=brightness,query=q.tolist(),targets=data['ids'].tolist(),
                    frames=data['frames'].tolist())
        gt=gt.float()/255
    assert previous['frames']==report['frames'] and previous['counts']==data['counts'].tolist()
    report['diagnostics']=evaluate_diagnostics(cloud,info_map['front'],q,kr,gt,data if tum else None,est)
    pm=pose_metrics(est,ref)
    np.testing.assert_allclose(pm['ate_cm'],ref_ate,atol=1e-5)
    auc=float(compute_pose_metrics(torch.from_numpy(est),torch.from_numpy(ref),thresholds=(20,))['Auc_20'])
    report.update(**info_map,audit=audit,map_s=elapsed,counts=data['counts'].tolist(),ref=ref.tolist(),est=est.tolist(),
                  pose=posescore(est,ref),**pm,auc20=auc,twist=twist.tolist())
    write(result,report)
    print(s,arm,pm,report['scores']['log_affine'],elapsed)

def ablate(net,m,arm,head,lp):
    from tartanair_gaussian_data import decode_depth
    out=NOTE/(arm+'_ablation.json')
    meta=dict(program=digest(Path(__file__)),checkpoint=head)
    st=read(out) if out.exists() else dict(meta=meta,rows=[])
    assert st['meta']==meta
    rows=read(PLAN)['native'][len(st['rows']):]
    loader=DataLoader(StreamViews(rows,False),batch_size=None,num_workers=2,pin_memory=True)
    for item,batch in zip(rows,loader,strict=True):
        v,x,ct,k,y=unpack(batch,item)
        geo=frozen_geometry(net,v)
        env,seq=item[0].split('/')
        folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/env/'Data_easy'/seq/'depth_lcam_front'
        raw=np.stack([cv2.resize(decode_depth(folder/f'{j:06}_lcam_front_depth.png'),(640,480),
                                 interpolation=cv2.INTER_NEAREST) for j in range(item[1],item[1]+15,2)])
        gt=torch.from_numpy(raw).cuda()
        mask=(gt>.1)&(gt<=200)&gt.isfinite()
        row=dict(scene=item[0],i=item[1],variants={})
        for mode in ('full','reverse','fixed','linear','identity','no_fusion'):
            pred=m(geo,v,x,ct,k,mode)
            q=pred['mid']
            img,_,_=project(pred,q,y['ks'].expand(7,3,3))
            res=assess(img,y['interior'])
            res['gray']=assess(pred['source'],y['src'])['cal']
            res['gray_edge']=assess(pred['source'],y['src'])['edge_f1']
            est=pred['poses'].double().cpu().numpy()
            ref=y['track'][::2].double().cpu().numpy()
            res.update(pose_metrics(est,ref))
            d=F.interpolate(pred['depth'][:,None],(480,640),mode='bilinear',align_corners=False)[:,0][mask]
            ratio=(d*(gt[mask]/d.clamp_min(1.e-6)).median()/gt[mask]).clamp_min(1.e-5)
            res.update(absrel=float((ratio-1).abs().mean()),delta1=float((torch.maximum(ratio,1/ratio)<1.25).float().mean()))
            dense=pred['poses'].new_empty(15,4,4)
            dense[::2]=pred['poses']
            dense[1::2]=q
            ds=posescore(dense.double().cpu().numpy(),y['track'].double().cpu().numpy())
            res['mid_cm']=100*float(np.sqrt(np.mean(ds['ate2'][1::2])))
            res['dense_rot']=float(np.sqrt(np.mean(ds['rper2'])))
            fq=label_queries(pred['poses'],y)
            future,_,_=project(pred,fq,y['kq'].expand(3,3,3))
            res['future_native']=assess(future,y['future'])['cal']
            row['variants'][mode]=res
            del pred
        st['rows'].append(row)
        write(out,st)
        print(arm,len(st['rows']),{k:round(v['cal'],4) for k,v in row['variants'].items()})
    assert len(st['rows'])==48

@torch.inference_mode()
def main(gpu,mode):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.86)
    arm=ARMS[gpu]
    net,m,check,cfg=setup(arm)
    folder=EXPERIMENT/('test' if mode=='probe' else 'formal')/arm
    step=3 if mode=='probe' else STEPS
    path=folder/f'step_{step:06}.pt'
    st=torch.load(path,map_location='cpu',weights_only=True)
    assert st['config']==cfg and st['step']==step
    m.load_state_dict(st['decoder'],strict=True)
    m.eval().requires_grad_(False)
    head=digest(path)
    if mode=='probe':
        for s in [REPLICA[0],TUM[0]]:
            v,x,ct,k=stream(s)
            pred=m(frozen_geometry(net,v),v,x,ct,k)
            assert all(torch.isfinite(pred[key]).all() for key in CLOUD)
            print('shape',s,pred['total'])
        return
    lp=PerceptualMetrics('cuda')
    if mode=='ablate':ablate(net,m,arm,head,lp)
    else:
        assert read(NOTE/'selection.json')['results'][arm]['head']==head
        for s in REPLICA+TUM:external(net,m,arm,s,head,cfg,lp)
    check()
    print('complete',arm,mode)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
