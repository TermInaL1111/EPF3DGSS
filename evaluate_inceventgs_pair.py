"""Score a frozen EPF head and an IncEventGS scene on a fixed future-view suffix."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from dsec_data import camera_matrix, rectified_transform, resize_intrinsics
from eventscape_data import EventScapeArchive, EventScapeSequence
from image_metrics import PerceptualMetrics, gray_metrics


def hash_file(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def similarity(prediction, reference):
    """Map method camera centers into the metric frame using fit-time poses."""
    p, r = prediction[:, :3, 3], reference[:, :3, 3]
    x, y = p-p.mean(0), r-r.mean(0)
    left, singular, right = np.linalg.svd(y.T @ x)
    signs = np.array([1., 1., np.linalg.det(left @ right)])
    rotation = (left * signs) @ right
    scale = float((signs * singular).sum() / np.square(x).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Divergent source trajectory or degenerate scale fit')
    translation = r.mean(0)-scale*(rotation @ p.mean(0))
    errors = np.linalg.norm(scale*p @ rotation.T+translation-r, axis=1)
    return scale, rotation, translation, errors


def orientation_similarity(prediction, reference):
    """Set the gauge rotation from the source camera axes, then fit center scale."""
    basis = reference[:, :3, :3] @ prediction[:, :3, :3].transpose(0, 2, 1)
    left, _, right = np.linalg.svd(basis.mean(0))
    signs = np.array([1., 1., np.linalg.det(left @ right)])
    rotation = (left * signs) @ right
    p, r = prediction[:, :3, 3], reference[:, :3, 3]
    x, y = p - p.mean(0), r - r.mean(0)
    scale = float(((x @ rotation.T) * y).sum() / np.square(x).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Could not fit a positive scale with the source camera orientation gauge')
    translation = r.mean(0) - scale * (rotation @ p.mean(0))
    errors = np.linalg.norm(scale * p @ rotation.T + translation - r, axis=1)
    return scale, rotation, translation, errors


def query_in_method_frame(queries, rotation, translation, scale):
    result = queries.copy()
    result[:, :3, :3] = rotation.T @ queries[:, :3, :3]
    result[:, :3, 3] = (queries[:, :3, 3]-translation) @ rotation / scale
    return result


def reference_targets(meta, poses, count, root):
    frames = meta['frame_ids'][count:]
    queries = poses[count:]
    k = np.array(meta['intrinsics'])
    if meta['dataset'] == 'dsec':
        scene = root / meta['sequence']
        calibration = yaml.safe_load((scene / 'calibration/cam_to_cam.yaml').read_text())
        rgb = calibration['intrinsics']['camRect1']
        k = resize_intrinsics(camera_matrix(rgb['camera_matrix']), rgb['resolution'], (640,480))
        queries = queries @ np.linalg.inv(rectified_transform(calibration, 1, 0))
        images = [cv2.imread(str(scene / f'images/left/rectified/{frame:06}.png'), cv2.IMREAD_GRAYSCALE)
                  for frame in frames]
        if any(img is None for img in images):
            raise FileNotFoundError('Missing rectified DSEC targets')
        images = [cv2.resize(img, (640,480), interpolation=cv2.INTER_AREA) for img in images]
    else:
        with closing(EventScapeArchive(root)) as archive:
            scene = EventScapeSequence(archive, meta['sequence'])
            images = [cv2.cvtColor(scene.rgb(frame), cv2.COLOR_RGB2GRAY) for frame in frames]
    k[:2, 2] += .5
    return np.stack(images), queries, k


def inc_cloud(state):
    splats = state['splats']
    background = [1.,0.,159./255.][state['background']]
    cloud = (splats['means'], splats['quats'], splats['scales'].exp(), splats['opacities'].sigmoid(),
             splats['sh0'])
    # The upstream renderer pins SH degree to zero regardless of the saved coefficient count.
    options = dict(sh_degree=0, backgrounds=torch.full((1,3),background,device='cuda'),
                   rasterize_mode=state['rasterize_mode'], packed=state['packed'])
    return tuple(t.cuda() for t in cloud), options


def epf_cloud(args, meta, events, times, positions, *, zero=False):
    from event_dvlt import EventDVLT, load_scene_weights, voxelize

    model = EventDVLT(args.assets).cuda().eval()
    checkpoint = torch.load(args.epf_weights, map_location='cpu', weights_only=True)
    steps, use_f3 = load_scene_weights(model, checkpoint)
    width = checkpoint.get('image_size', 224)
    height = width * 3 // 4
    if use_f3:
        raise ValueError('This common event input requires the frozen no-F³ EPF model')
    native = np.array(meta['image_size'])
    packets = []
    intervals = np.searchsorted(events[:, 2], times.astype(events.dtype))
    if (np.diff(intervals) <= 0).any():
        raise ValueError('Every source frame must have one nonempty preceding event packet')
    for i in positions:
        source = events[intervals[i-1]:intervals[i]].astype(np.float64).T
        source[:2] *= (np.array([640,480])/native)[:,None]
        packets.append(voxelize(source))
    batch = torch.stack(packets)[None].cuda()
    if zero:
        batch.zero_()
    k = resize_intrinsics(np.array(meta['intrinsics']), native, (width,height))
    intrinsics = torch.from_numpy(k).float().cuda()[None,None].expand(1,len(positions),3,3)
    select = getattr(args, 'epf_gs_view_count', None)
    hook = None
    if select is not None:
        if model.head_type != 'octree_pixel_visibility_pixel_attributes':
            raise ValueError('Gaussian source selection requires the frozen pixel-first head')
        selected = gaussian_view_indices(len(positions), select)
        hook = model.gs_head.register_forward_pre_hook(
            lambda _module, inputs, keywords: select_gaussian_views(inputs, keywords, selected),
            with_kwargs=True)
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            cloud = model(batch, batch.new_zeros((1,len(positions),32,96,128)), steps=steps,
                          source_cameras=(intrinsics,None), return_geometry=True, image_size=(height,width))
    finally:
        if hook is not None:
            hook.remove()
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    raw = cloud['fitted_c2w'][0]
    poses = torch.linalg.solve(raw[:1],raw).clone()
    poses[:, :3, 3] *= cloud['metric_scale']
    items = tuple(cloud[k][0].float() for k in ('centers','quats','scales','opacity','gray'))
    return items, dict(packed=False, eps2d=.25), poses.double().cpu().numpy(), seconds, int(intervals[-1]-intervals[0])


def gaussian_view_indices(count, selected):
    if not 2 <= selected <= count:
        raise ValueError('Select between two and all available source views')
    return np.linspace(0, count - 1, selected, dtype=int).tolist()


def select_gaussian_views(inputs, keywords, selected):
    pyramid, appearance, points, valid = inputs
    view_geometry = keywords['view_geometry']
    views = appearance.shape[0]
    assert points.shape[0] == view_geometry[0].shape[0] == 1
    assert keywords['boundary'] is None and keywords['source_intrinsics'] is None
    assert keywords.get('allocation_detail') is None
    points = points.reshape(1, views, -1, 3)[:, selected].flatten(1, 2)
    valid = valid.reshape(1, views, -1)[:, selected].flatten(1, 2)
    confidence = keywords['confidence'].reshape(1, views, -1)[:, selected].flatten(1, 2)
    geometry = tuple(x[:, selected] if x is not None else None for x in view_geometry)
    pyramid = [features[selected] for features in pyramid]
    return (pyramid, appearance[selected], points, valid), dict(keywords, confidence=confidence, view_geometry=geometry)


def render(cloud, options, queries, k, w, h):
    from gsplat import rasterization

    views = torch.from_numpy(np.linalg.inv(queries)).float().cuda()
    k = torch.from_numpy(k).float().cuda()[None]
    return torch.stack([rasterization(*cloud, view[None], k, w, h,
                                      **options)[0][0,:,:,0].clamp(0,1) for view in views])


def aligned_scores(prediction, target_bytes, perceptual):
    """EventNeRF scene-wide log-affine correction and its pooled PSNR."""
    quantized = (prediction.clamp(0,1) * 255).to(torch.uint8).double()/255
    target = target_bytes.double()/255
    x = (quantized.pow(2.2)+.1).log()
    y = (target.pow(2.2)+.1).log()
    centered = x-x.mean()
    slope = ((y-y.mean())*centered).mean()/centered.square().mean().clamp_min(1e-14)
    bias = y.mean()-slope*x.mean()
    recovered = ((slope*x+bias).exp()-.1).clamp_min(0).pow(1/2.2)
    mse = (recovered-target).square().mean()
    snapped = ((recovered*255).clamp(0,255).to(torch.uint8).float()/255)
    # scikit-image defaults used by EventNeRF: 7x7 uniform window, sample covariance, valid border.
    def pool(t):
        return F.avg_pool2d(t[:,None],7,stride=1)[:,0]

    y = target.float()
    mx, my = pool(snapped), pool(y)
    vx, vy = (pool(snapped.square())-mx.square())*49/48, (pool(y.square())-my.square())*49/48
    covariance = (pool(snapped*y)-mx*my)*49/48
    ssim = (((2*mx*my+.01**2)*(2*covariance+.03**2)) /
            ((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))).mean((1,2))
    rows = [dict(ssim=float(ssim[i]),
                 psnr=float(-10*(recovered[i]-target[i]).square().mean().clamp_min(1e-12).log10()),
                 **perceptual(frame[None],target[i:i+1].float())) for i,frame in enumerate(snapped)]
    return rows, dict(psnr=float(-10*mse.clamp_min(1e-12).log10()),
                      slope=float(slope), offset=float(bias)), snapped


def score_views(rendered, target, perceptual):
    direct_psnr, direct_ssim = gray_metrics(rendered, target.float()/255)
    corrected, brightness, aligned = aligned_scores(rendered, target, perceptual)
    rows = [dict(direct=dict(psnr=float(direct_psnr[i]), ssim=float(direct_ssim[i]),
                            **perceptual(rendered[i:i+1], target[i:i+1].float()/255)),
                 log_affine=corrected[i])
            for i in range(len(target))]
    metrics = {mode: {key: fmean(row[mode][key] for row in rows) for key in rows[0][mode]}
               for mode in ('direct','log_affine')}
    metrics['log_affine']['psnr_pooled'] = brightness['psnr']
    return rows, metrics, brightness, aligned


@torch.inference_mode()
def evaluate(args):
    meta = json.loads((args.clip/'export.json').read_text())
    fit_path = args.workspace / 'fit_input'
    fitted = json.loads((fit_path/'export.json').read_text())
    if fitted['source_export_sha256'] != hash_file(args.clip/'export.json'):
        raise ValueError('Wrong original sequence for this fitted prefix')
    cut = len(fitted['frame_ids'])
    times = np.loadtxt(args.clip/'poses_ts.txt')
    refs = np.loadtxt(args.clip/'traj.txt').reshape(-1,4,4)
    positions = list(range(1,cut))
    stream = fit_path/'event_threshold_0.1/gray_events_data.npy'
    events = np.load(stream, mmap_mode='r')
    if len(events) != fitted['event_count'] or events[-1,2] >= times[cut-1]:
        raise ValueError('Fitted event file crosses the published holdout boundary')
    events = events.astype(np.float32)
    checkpoint = args.workspace / 'event_only' / 'scene.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state['config_sha256'] != hash_file(args.workspace/'clip_config.yaml'):
        raise ValueError('IncEventGS state and fitting configuration disagree')
    indices = [state['frames'].index(i) for i in positions]
    if not np.allclose(np.array(state['timestamps'])[indices], times[positions], rtol=0, atol=.0002):
        raise ValueError('Estimated and reference fitted frame times disagree')
    estimated = state['camera_to_world'][indices].double().numpy()
    images, queries, k = reference_targets(meta,refs,cut,args.root)
    target = torch.from_numpy(images).cuda()
    h, w = images.shape[-2:]
    perceptual = PerceptualMetrics('cuda')
    rows = [dict(frame_id=i, relative_time_seconds=float(t), query_c2w=q.tolist(), scores={})
            for i,t,q in zip(meta['frame_ids'][cut:],times[cut:],queries,strict=True)]
    summary, panels, raw_images = {}, [target.float()/255], {'target': images}
    inc, inc_options = inc_cloud(state)
    arms = [('inceventgs', inc, inc_options, estimated, state['optimization_seconds'], positions)]
    epf, epf_options, trajectory, seconds, used_events = epf_cloud(args,meta,events,times[:cut],positions)
    arms.append(('epf', epf, epf_options, trajectory, seconds, positions))
    if getattr(args, 'zero_control', False):
        empty, options, poses, elapsed, count = epf_cloud(args, meta, events, times[:cut], positions, zero=True)
        if count != used_events:
            raise ValueError('Zero control must use identical source intervals')
        arms.append(('epf_zero', empty, options, poses, elapsed, positions))
    orientation_gauge = getattr(args, 'audit_orientation_gauge', False)
    evaluations = [(arm, False) for arm in arms]
    if orientation_gauge:
        evaluations.extend((arm, True) for arm in arms if orientation_gauge == 'all' or arm[0] != 'inceventgs')
    epf_alignment = {}
    for (method, cloud, options, prediction, seconds, ids), use_orientations in evaluations:
        name = f'{method}_orientation_gauge' if use_orientations else method
        # Hold query cameras fixed for the event ablation. An all-zero
        # trajectory can be degenerate and cannot establish a camera gauge.
        if method == 'epf_zero':
            scale, rotation, translation = epf_alignment[use_orientations]
            errors = np.linalg.norm(scale * prediction[:, :3, 3] @ rotation.T
                                    + translation - refs[ids, :3, 3], axis=1)
        else:
            fit = orientation_similarity if use_orientations else similarity
            scale, rotation, translation, errors = fit(prediction, refs[ids])
            if method == 'epf':
                epf_alignment[use_orientations] = scale, rotation, translation
        query = query_in_method_frame(queries,rotation,translation,scale)
        rendered = render(cloud,options,query,k,w,h)
        raw_images[name] = rendered.cpu().numpy()
        scores, metrics, brightness, aligned = score_views(rendered,target,perceptual)
        panels.extend((rendered,aligned))
        for row, item, pose in zip(rows,scores,query,strict=True):
            row['scores'][name] = dict(item, query_in_model_frame=pose.tolist())
        summary[name] = dict(metrics=metrics, brightness=brightness, seconds=seconds, source_scale=scale,
                             source_rotation=rotation.tolist(), source_translation=translation.tolist(),
                             ate_m=float(np.sqrt(np.mean(errors**2))), source_errors_m=errors.tolist(),
                             source_pose_prediction=prediction.tolist())
    montage = torch.cat([torch.cat([panel[i] for panel in panels], dim=1) for i in range(len(rows))])
    if not cv2.imwrite(str(args.preview), montage.mul(255).round().byte().cpu().numpy()):
        raise OSError(f'Cannot write {args.preview}')
    payload = args.out.with_suffix('.npz')
    temp = payload.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **raw_images)
    temp.replace(payload)
    return dict(dataset=meta['dataset'],sequence=meta['sequence'],reference=meta['reference'],
                split=f'fixed {cut}-frame prefix / {len(rows)} held-out future images and events',
                fit_frames=fitted['frame_ids'],input_intervals=len(positions),
                fit_event_count_on_disk=len(events),fit_event_count=used_events,fit_seconds=float(times[cut-1]),
                fit_event_sha256=hash_file(stream), inc_config_sha256=state['config_sha256'],
                inc_checkpoint_sha256=hash_file(checkpoint), inc_commit=state['upstream_commit'],
                inc_seed=state['seed'],epf_weights_sha256=hash_file(args.epf_weights),
                query_intrinsics=k.tolist(),query_image_size=[w,h],source_poses_reference=refs[positions].tolist(),
                direct_metrics='mean per-view PSNR and 11x11 Gaussian SSIM, LPIPS Alex/VGG, [0,1] grayscale',
                log_affine_metrics='one EventNeRF gamma/log transform per method and scene; pooled PSNR, '
                '7x7 uniform SSIM and LPIPS Alex/VGG after correction',
                source_alignment='Sim(3) fit on fitted source centers only, query poses transformed into model gauge',
                **({'orientation_gauge_alignment': 'Rotation from fit-prefix camera axes; scale and shift from source centers'}
                   if orientation_gauge else {}),
                **({'epf_gaussian_source_frames': [fitted['frame_ids'][positions[i]] for i in
                        gaussian_view_indices(len(positions), args.epf_gs_view_count)]}
                   if getattr(args, 'epf_gs_view_count', None) is not None else {}),
                **({'zero_control_alignment': 'Reuses real-event EPF source Sim(3) and query cameras'}
                   if getattr(args, 'zero_control', False) else {}),
                float_renders=dict(path=str(payload.resolve()),sha256=hash_file(payload)),
                metrics=summary,results=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('clip','workspace','root','assets','epf_weights','out','preview'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--zero-control', action='store_true', help='Also score a zero voxel input using the real-event EPF query cameras')
    parser.add_argument('--epf-gs-view-count', type=int,
                        help='Keep all EPF recurrent inputs but use only this many views for Gaussian decoding')
    parser.add_argument('--audit-orientation-gauge', nargs='?', const='epf', choices=('epf', 'all'),
                        help='Also render with a camera-axis fit on the same source prefix')
    args = parser.parse_args()
    result = evaluate(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
