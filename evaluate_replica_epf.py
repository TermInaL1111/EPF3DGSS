"""Zero-shot EPF geometry and NVS at the published IncEventGS Replica timestamps."""

import argparse
from bisect import bisect_left
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml
from gsplat import rasterization

from dsec_data import camera_matrix, resize_intrinsics
from evaluate_inceventgs_pair import aligned_scores, score_views
from evaluate_tumvie_trajectory import append_clip
from event_dvlt import EventDVLT, load_scene_weights, voxelize
from image_metrics import PerceptualMetrics, gray_metrics
from scripts.review_inceventgs_archive import sim3_errors


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def cohort(config, frame_count):
    data = config['data']
    fit = np.arange(frame_count)[::data['interval_selection']][data['training_start_index']:data['training_end_index']]
    queries = np.arange(config['eval_start_idx'], config['eval_end_idx'], config['eval_step_size'])
    if len(fit)<3 or not len(queries) or queries[0]<fit[0] or queries[-1]>fit[-1]:
        raise ValueError('Replica query timestamps must lie inside the official fitting span')
    if np.isin(queries,fit).any():
        raise ValueError('Evaluation targets must be between captured fitting frames')
    sources = fit[1:]
    insert = np.searchsorted(sources, queries).clip(1, len(sources)-1)
    return fit, queries, np.column_stack([sources[insert-1], sources[insert]])


def load_voxels(events, times, fit, size):
    lower = float(times[fit[0]])
    return {frame: replica_voxel(events, float(times[frame]), size, lower) for frame in fit[1:]}


def replica_voxel(events, time, size, lower):
    event_times = events[:, 2]
    start = bisect_left(event_times, max(lower, time - .05))
    stop = bisect_left(event_times, time)
    if start >= stop:
        raise ValueError(f'Empty Replica source packet at {time:g} s')
    x, y, t, p = np.array(events[start:stop], dtype=np.float64).T
    x = (x + .5) * 640 / size[0] - .5
    y = (y + .5) * 480 / size[1] - .5
    return voxelize((x, y, t, p))


def render_replica_view(cloud, query, calibration, size):
    image, _, _ = rasterization(cloud['centers'], cloud['quats'], cloud['scales'], cloud['opacity'], cloud['gray'],
                                torch.linalg.inv(query)[:, None], calibration[:, None], *size,
                                packed=False, eps2d=.25)
    return image[0, 0, :, :, 0].clamp(0, 1)


@torch.inference_mode()
def predict_trace_clips(model, voxels, frames, steps, *, reverse_order=False, image_size=(168,224)):
    from dvlt.common.rays import rays_to_pose

    width = min(18, len(frames))
    height_px, width_px = image_size
    starts = sorted({*range(0,len(frames)-width+1,9), len(frames)-width})
    for start in starts:
        order = frames[start:start+width]
        if reverse_order:
            order = order[::-1]
        voxel = torch.stack([voxels[i] for i in order])[None].cuda()
        field = voxel.new_zeros((1,width,32,96,128))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens,pos,_ = model.geometry(voxel,field,steps=steps,image_size=image_size)
            raw = model.backbone._decode(tokens,height_px,width_px,1,width,pos)
        rays = raw['rays'].float()
        pose,_ = rays_to_pose(rays,torch.ones_like(rays[...,0]),height_px,width_px,14)
        ordered = pose[0].cpu().double().numpy()
        yield start, ordered[::-1].copy() if reverse_order else ordered


def fit_trace(model, voxels, frames, steps, *, image_size=(168,224)):
    trajectory = None
    for start, pose in predict_trace_clips(model,voxels,frames,steps,image_size=image_size):
        trajectory,_ = append_clip(trajectory,pose,start)
    return trajectory


@torch.inference_mode()
def evaluate(args):
    config = yaml.safe_load(args.config.read_text())
    images = sorted((args.scene/'images').glob('*.jpg'))
    timestamps = args.scene/'poses_ts.txt'
    trajectory = args.scene/'traj.txt'
    times = np.loadtxt(timestamps)
    poses = np.loadtxt(trajectory).reshape(-1,4,4)
    if len(images)!=len(times) or len(poses)!=len(times) or not np.all(np.diff(times)>0):
        raise ValueError('Replica images, poses and increasing timestamps must agree')
    fit, queries, pairs = cohort(config,len(times))
    if not set(args.preview_frame).issubset(queries):
        raise ValueError('Preview frames must belong to the official Replica query set')
    native = config['cam']
    size = (native['W'],native['H'])
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    width = checkpoint.get('image_size', 224)
    if width not in (224,504):
        raise ValueError(f'Unsupported Replica model input width {width}')
    image_size = (width * 3 // 4, width)
    k = camera_matrix([native[key] for key in ('fx','fy','cx','cy')])
    k_source = torch.from_numpy(resize_intrinsics(k,size,image_size[::-1])).float().cuda()[None,None].expand(1,2,3,3)
    k[:2,2] += .5
    k_query = torch.from_numpy(k).float().cuda()[None]
    stream = args.scene/'event_threshold_0.1/gray_events_data.npy'
    events = np.load(stream,mmap_mode='r')
    if events.ndim!=2 or events.shape[1]!=4:
        raise ValueError('Expected Replica event rows x, y, timestamp in seconds, polarity')
    voxels = load_voxels(events,times,fit,size)
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model, checkpoint)
    if f3:
        raise ValueError('Expected the frozen no-F³ EPF checkpoint')
    tracked = fit[1:]
    pose_report = None
    if not args.zero_events:
        prediction = fit_trace(model, voxels, tracked, steps,image_size=image_size)
        errors, scale = sim3_errors(prediction[:, :3, 3], poses[tracked, :3, 3])
        pose_report = dict(frames=tracked.tolist(), timestamps_seconds=times[tracked].tolist(),
                           predicted_c2w=prediction.tolist(), reference_c2w=poses[tracked].tolist(),
                           sim3_scale=scale, errors_m=errors.tolist(), ate_m=float(np.sqrt(np.mean(errors**2))))
    rendered, expected, rows = [], [], []
    controls = {name: [] for name in ('reference_poses','source_gray','reference_poses_and_gray')}
    if args.source_controls:
        from train_dsec_gaussians import source_color_control

    def render_cloud(cloud, query):
        return render_replica_view(cloud, query, k_query, size)

    for frame,(left,right) in zip(queries,pairs,strict=True):
        target = cv2.imread(str(images[frame]),cv2.IMREAD_GRAYSCALE)
        if target is None or target.shape[::-1]!=size:
            raise ValueError(f'Replica image size differs at frame {frame}')
        field = torch.zeros((1,2,32,96,128),device='cuda')
        packet = torch.stack((voxels[left],voxels[right]))[None].cuda()
        if args.zero_events:
            packet.zero_()
        query = torch.from_numpy(np.linalg.solve(poses[left],poses[frame])).float().cuda()[None]
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cloud = model(packet,field,steps=steps,source_cameras=(k_source,None),image_size=image_size)
        rendered.append(render_cloud(cloud,query))
        torch.cuda.synchronize()
        expected.append(target)
        rows.append(dict(target_frame=int(frame),source_frames=[int(left),int(right)],
                         target_seconds=float(times[frame]),source_seconds=times[[left,right]].tolist(),
                         forward_render_seconds=perf_counter()-start))
        if args.source_controls:
            calibrated = torch.from_numpy(np.linalg.solve(poses[left],poses[[left,right]])).float().cuda()
            predicted = torch.eye(4,device=packet.device).repeat(2,1,1)
            predicted[1,:3,:3] = cloud['rotation'][0]
            predicted[1,:3,3] = cloud['translation'][0]
            gray = torch.as_tensor(np.stack([cv2.imread(str(images[i]), cv2.IMREAD_GRAYSCALE)
                                            for i in (left,right)]), device=packet.device).float()/255
            with torch.autocast('cuda',dtype=torch.bfloat16):
                guide = model(packet,field,steps=steps,source_cameras=(k_source,calibrated[None]),image_size=image_size)
            controls['reference_poses'].append(render_cloud(guide,query))
            for label, gaussians, views in (('source_gray',cloud,predicted), ('reference_poses_and_gray',guide,calibrated)):
                colored = source_color_control(gaussians,views,k_query[0],gray)
                controls[label].append(render_cloud(colored,query))
    rendered = torch.stack(rendered)
    target = torch.from_numpy(np.stack(expected)).cuda()
    perceptual = PerceptualMetrics('cuda')
    adjusted, correction, aligned = aligned_scores(rendered,target,perceptual)
    psnr,ssim = gray_metrics(rendered,target.float()/255)
    for i,row in enumerate(rows):
        row['direct_grayscale'] = dict(psnr=float(psnr[i]),ssim=float(ssim[i]),
                                       **perceptual(rendered[i:i+1],target[i:i+1].float()/255))
        row['log_affine_grayscale'] = adjusted[i]
    summary = {arm: {key:fmean(row[arm][key] for row in rows) for key in rows[0][arm]}
               for arm in ('direct_grayscale','log_affine_grayscale')}
    summary['log_affine_grayscale']['psnr_pooled'] = correction['psnr']
    args.out.mkdir(parents=True,exist_ok=True)
    preview_indices = (np.flatnonzero(np.isin(queries, args.preview_frame))
                       if args.preview_frame else (0, len(rows)//2, len(rows)-1))
    for i in preview_indices:
        example = torch.cat((target[i].float()/255,rendered[i],aligned[i]),dim=1)
        if not cv2.imwrite(str(args.out/f'frame{queries[i]:06}.png'),example.mul(255).round().byte().cpu().numpy()):
            raise OSError(f'Could not save frame {queries[i]}')
    report = dict(scene=args.scene.name, method='EPF zero-shot', config_sha256=digest(args.config),
                  weights_sha256=digest(args.weights), timestamp_sha256=digest(timestamps),
                  reference_pose_sha256=digest(trajectory), events_sha256=digest(stream),
                  resolution=list(size), model_input_size=list(image_size[::-1]),
                  head=model.head_type, upstream_fit_frames=fit.tolist(), source_event_window_ms=50,
                  target_camera='fixed reference target in first-source coordinates; EPF predicts source poses',
                  source_policy='neighbouring fit frames with preceding events; earliest target uses two later frames',
                  depth='image and pose evaluation only', scores=summary, brightness=correction, rows=rows,
                  trajectory=pose_report)
    adaptation = checkpoint.get('replica_adaptation')
    if adaptation is not None:
        report['method'] = f"EPF Replica adaptation ({adaptation['arm']})"
        report['adaptation'] = adaptation
    if args.zero_events:
        report['input_events'] = 'zero'
    (args.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.source_controls:
        all_scores = {}
        first_preview = [target[0].float()/255, rendered[0]]
        for name, images in controls.items():
            changes = torch.stack(images)
            control_rows, metrics, fit, _ = score_views(changes,target,perceptual)
            all_scores[name] = dict(scores=metrics, brightness=fit, rows=control_rows)
            first_preview.append(changes[0])
        panel = torch.cat(first_preview,dim=1).mul(255).round().byte().cpu().numpy()
        if not cv2.imwrite(str(args.out/'source_controls.png'),panel):
            raise OSError('Could not save source control renders')
        data = dict(baseline=summary, frames=[int(frame) for frame in queries], controls=all_scores)
        (args.out/'source_controls.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene','config','assets','weights','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--source-controls', action='store_true',
                        help='Compare source pose and gray interventions on the same official queries')
    parser.add_argument('--zero-events', action='store_true', help='Use an empty source packet for each NVS query')
    parser.add_argument('--preview-frame', type=int, action='append', default=[],
                        help='Save this official query instead of the default previews (repeatable)')
    evaluate(parser.parse_args())
