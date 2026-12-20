"""Evaluate the frozen 504 ray head once per Replica scene, with no target-conditioned map."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from dsec_data import camera_matrix, resize_intrinsics
from evaluate_replica_epf import render_replica_view
from evaluate_inceventgs_pair import score_views
from event_dvlt import EventDVLT, load_scene_weights, voxelize
from image_metrics import PerceptualMetrics
from scripts.review_inceventgs_archive import sim3_errors

# Use IncEventGS's PyPose, without overriding DVLT's Hugging Face version.
sys.path.append('/data/userwj/projects/epf-deps/inceventgs-python')
import pypose as pp

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'md/nextplan/1215_indoor_protocol'
RESULTS = ROOT / 'results/replica_shared_1215'
WEIGHTS = Path('/data/userwj/epf-runs/ray_research_504_1209/spatial_control_train/step_012000.pt')
ARCHIVE = ROOT / 'results/replica_epf/ray_continuations_504_1210/spatial_control'
MAP_KEYS = ('centers', 'scales', 'quats', 'opacity', 'gray')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def inputs(name):
    info = next(r for r in json.loads((MANIFEST/'replica_scenes.json').read_text())['scenes']
                if r['scene'] == name)
    keys = ['t_start_s', 't_stop_s', 'start_index', 'stop_exclusive', 'count', 'sha256_xytimep_f32']
    with (MANIFEST/'replica_intervals.csv').open() as f:
        parts = [{k:r[k] for k in keys} for r in csv.DictReader(f) if r['scene']==name]
    require(len(parts)==49, 'Incomplete intervals')
    knots = np.array([float(parts[0]['t_start_s'])]+[float(r['t_stop_s']) for r in parts])
    require(np.allclose(np.diff(knots), .1), 'Unexpected event schedule')
    return info, parts, knots


def build_voxels(info, parts, knots):
    raw = np.load(info['source_file'], mmap_mode='r')
    w, h = info['intrinsics']['W'], info['intrinsics']['H']
    # Assign each input event to the nearest endpoint, with midpoint ties going right.
    # No use of query timestamps, target images, or poses.
    packet_counts = []
    volumes = []

    def append(block):
        x,y,t,p = block.astype(np.float64).T
        require(len(t) and t.min()<t.max() and np.all(np.diff(t)>=0), 'Invalid packet')
        require(x.min()>=0 and x.max()<w and y.min()>=0 and y.max()<h, 'Out of raster')
        volumes.append(voxelize(((x+.5)*640/w,(y+.5)*480/h,t,p)))
        packet_counts.append(len(block))

    prev = None
    for i, r in enumerate(parts):
        left, right = int(r['start_index']), int(r['stop_exclusive'])
        require(float(r['t_start_s'])==knots[i] and right-left==int(r['count']), 'Bad interval')
        if i:
            require(left==int(parts[i-1]['stop_exclusive']), 'Input gap or overlap')
        block = np.ascontiguousarray(raw[left:right], dtype=np.float32)
        require(hashlib.sha256(block).hexdigest()==r['sha256_xytimep_f32'], 'Event hash mismatch')
        cut = np.searchsorted(block[:,2], np.float32(knots[i:i+2].mean()))
        append(block[:cut] if prev is None else np.concatenate([prev,block[:cut]]))
        prev = block[cut:]
    append(prev)
    require(len(volumes)==50 and sum(packet_counts)==info['delivered'], 'Lost or duplicated events')
    vox = torch.stack(volumes)
    require(torch.isfinite(vox).all() and (vox.flatten(1).abs().sum(1)>0).all(), 'Bad volume')
    return vox, dict(packet_counts=packet_counts, events=sum(packet_counts),
                     voxel_sha256=hashlib.sha256(vox.numpy()).hexdigest())


def interpolate(poses, knots, seconds):
    # IncEventGS main.py get_poses_lie(mode='linear') uses absolute Lie coordinates.
    times = np.asarray(seconds)
    right = np.searchsorted(knots,times)
    require(((right>0)&(right<len(knots))).all(), 'Only interpolation is permitted')
    left = right-1
    tau = torch.as_tensor((times-knots[left])/(knots[right]-knots[left]), dtype=poses.dtype)[:,None]
    se3 = pp.from_matrix(poses, ltype=pp.SE3_type, atol=1e-4, rtol=1e-4).Log().tensor()
    return pp.se3(se3[left]*(1-tau)+se3[right]*tau).Exp().matrix()


def unit_test():
    p = torch.tensor([[.3,-.2,.1,.05,-.35,.1],[-.4,.1,.3,-.5,.05,.15]],dtype=torch.float64)
    actual = interpolate(pp.se3(p).Exp().matrix(),np.array([1.,2.]),[1.25])
    torch.testing.assert_close(actual,pp.se3(.75*p[:1]+.25*p[1:]).Exp().matrix())
    try:
        interpolate(pp.se3(p).Exp().matrix(),np.array([1.,2.]),[2.1])
    except ValueError:
        return
    raise AssertionError('Extrapolation was accepted')


def calibration(info):
    c = info['intrinsics']
    size = c['W'],c['H']
    k = camera_matrix([c[key] for key in ['fx','fy','cx','cy']])
    return size, k


def predict(views, info, model, steps):
    size, k = calibration(info)
    source_k = torch.from_numpy(resize_intrinsics(k,size,(504,378))).float().cuda()
    packet = views[None].cuda()
    field = packet.new_zeros((1,len(views),32,96,128))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred = model(packet,field,steps=steps,source_cameras=(source_k.expand(1,len(views),3,3),None),
                     return_geometry=True,image_size=(378,504))
    poses = pred['fitted_c2w'][0].float()
    poses = torch.linalg.solve(poses[:1],poses)
    poses[:,:3,3] *= pred['metric_scale']
    torch.testing.assert_close(poses[1,:3,3], pred['translation'][0])
    require(torch.isfinite(poses).all() and len(poses)==50,'Nonfinite source trajectory')
    cloud = {k:pred[k].float() for k in MAP_KEYS}
    require(all(torch.isfinite(v).all() for v in cloud.values()),'Nonfinite map')
    return cloud,poses.cpu()


def evidence(info, knots):
    name = info['scene']
    base = Path(info['source_file']).parents[1]
    old = json.loads((ARCHIVE/name/'results.json').read_text())
    require(digest(base/'traj.txt')==old['reference_pose_sha256'], 'Changed reference trajectory')
    require(digest(base/'poses_ts.txt')==old['timestamp_sha256'], 'Changed clock')
    times = np.loadtxt(base/'poses_ts.txt')
    ref = np.loadtxt(base/'traj.txt').reshape(-1,4,4)
    jpgs = sorted((base/'images').glob('*.jpg'))
    with (MANIFEST/'replica_intervals.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['scene']==name]
    query = [int(r['query_frame']) for r in rows]
    frames = [int(rows[0]['first_frame'])]+[int(r['last_frame']) for r in rows]
    require(np.array_equal(times[frames],knots) and frames[1:]==old['trajectory']['frames'],'Bad source IDs')
    require(np.array_equal(times[query],[float(r['query_t_s']) for r in rows]), 'Bad query times')
    require(len(set(query))==49 and not set(query).intersection(frames), 'Bad target set')
    for r, q in zip(rows,query,strict=True):
        require(digest(jpgs[q])==r['gt_jpg_sha256'],'Target hash mismatch')
    return frames,ref[frames],query,times[query],[jpgs[q] for q in query]


def trajectory_metrics(poses, ref):
    errors,scale = sim3_errors(poses[1:,:3,3],ref[1:,:3,3])
    dp,dr = [np.linalg.solve(x[:-1],x[1:]) for x in (poses,ref)]
    cosine = ((dp[:,:3,:3]*dr[:,:3,:3]).sum((1,2))-1)/2
    rotation = np.degrees(np.arccos(cosine.clip(-1,1)))
    a,b = dp[:,:3,3],dr[:,:3,3]
    norm = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    valid = (np.linalg.norm(b,axis=1)>=.001) & (norm>1e-12)
    direction = np.degrees(np.arccos(((a[valid]*b[valid]).sum(1)/norm[valid]).clip(-1,1)))
    return dict(ate_cm=100*np.sqrt(np.mean(errors**2)),sim3_scale=scale,
                position_error_m=errors.tolist(),median_rotation_deg=float(np.median(rotation)),
                median_signed_translation_deg=float(np.median(direction)) if len(direction) else None,
                direction_pairs=len(direction),reversals=int((direction>90).sum()))


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def evaluate(cloud, poses, knots, info, out, timings):
    frames,ref,query,times,paths = evidence(info,knots)
    size,k = calibration(info)
    k[:2,2] += .5
    k = torch.from_numpy(k).float().cuda()[None]
    views = interpolate(poses,knots,times)
    imgs,targets,rows = [],[],[]
    for frame,sec,view,path in zip(query,times,views,paths,strict=True):
        t = clock()
        img = render_replica_view(cloud,view.cuda()[None],k,size)
        seconds = clock()-t
        require(torch.isfinite(img).all(), 'Nonfinite render')
        predpath = out/f'frame{frame:06}.jpg'
        imageio.imwrite(predpath,(img.cpu().numpy()*255).astype(np.uint8))
        imgs.append(cv2.imread(str(predpath),cv2.IMREAD_GRAYSCALE))
        targets.append(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE))
        rows.append(dict(frame=frame,timestamp_s=sec,render_s=seconds,query_c2w=view.tolist(),
                         jpeg_sha256=digest(predpath)))
    timings['render_median_s'] = float(np.median([r['render_s'] for r in rows]))
    timings['first_render_s'] = rows[0]['render_s']
    timings['peak_mib_through_render'] = torch.cuda.max_memory_allocated()/2**20
    scored,summary,brightness,_ = score_views(torch.from_numpy(np.stack(imgs)).float().cuda()/255,
                                              torch.from_numpy(np.stack(targets)).cuda(),PerceptualMetrics('cuda'))
    for r,s in zip(rows,scored,strict=True):
        r.update(s)
    return dict(frames=frames,predicted_c2w=poses.tolist(),trajectory=trajectory_metrics(poses.numpy(),ref),
                scores=summary,brightness=brightness,rows=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','run'])
    parser.add_argument('scene', choices=['room0','room2','office0','office2','office3'])
    args = parser.parse_args()
    unit_test()
    info,parts,knots = inputs(args.scene)
    old = json.loads((ARCHIVE/args.scene/'results.json').read_text())
    require(digest(WEIGHTS)==old['weights_sha256'], 'Changed checkpoint')
    out = RESULTS/args.scene
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='run':
        require(not (out/'results.json').exists(),'Completed results already exist')
    start = perf_counter()
    views,audit = build_voxels(info,parts,knots)
    timings = dict(input_with_hash_s=perf_counter()-start)
    audit.update(scene=args.scene,weights_sha256=old['weights_sha256'],input_shape=list(views.shape),
                 intervals=len(parts),seconds=info['seconds'],intervals_sha256=digest(MANIFEST/'replica_intervals.csv'),
                 algorithm='nearest public endpoint, ties right, first/last half duration',knots_s=knots.tolist())
    print('inputs',audit['events'],audit['voxel_sha256'],flush=True)
    if args.mode=='audit':
        evidence(info,knots)
        write(out/'audit.json',audit)
        print('CPU audit passed',args.scene)
        return
    require(json.loads((out/'audit.json').read_text())==audit, 'Run CPU audit before GPU run')
    torch.manual_seed(42)
    require(torch.cuda.device_count()==1, 'Expected only GPU 0')
    t = clock()
    model = EventDVLT(Path('/data/userwj/checkpoints/epf')).cuda().eval()
    steps,f3 = load_scene_weights(model,torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    require(steps==16 and not f3 and model.head_type==old['head'], 'Incompatible model')
    timings['model_load_s'] = clock()-t
    t = clock()
    cloud,poses = predict(views,info,model,steps)
    timings['map_forward_s'] = clock()-t
    timings['peak_mib_map'] = torch.cuda.max_memory_allocated()/2**20
    print('map',cloud['centers'].shape,timings,flush=True)
    cache = Path.home()/'.cache/epf_replica_shared_1215'
    cache.mkdir(parents=True,exist_ok=True)
    dest = cache/(args.scene+'.pt')
    frozen = {k:v.cpu() for k,v in cloud.items()}
    torch.save(dict(cloud=frozen,poses=poses,audit=audit), dest)
    before = digest(dest)
    del model,views
    result = evaluate(cloud,poses,knots,info,out,timings)
    require(all(torch.equal(v.cpu(),frozen[k]) for k,v in cloud.items()),'Map changed between queries')
    result.update(audit=audit,head=old['head'],steps=steps,network_forwards=1,scene_updates=0,
                  gaussian_count=cloud['centers'].shape[1],map_path=str(dest),map_sha256=before,
                  map_file_bytes=dest.stat().st_size,timings=timings,device=torch.cuda.get_device_name(),
                  script_sha256=digest(Path(__file__)))
    write(out/'results.json',result)
    print(args.scene,result['scores'],result['trajectory']['ate_cm'],timings)


if __name__=='__main__':
    main()
