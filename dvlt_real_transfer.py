"""Evaluate the trained event-DVLT/GS architecture on held-out real DAVIS flights."""
import argparse
import json
from pathlib import Path
import torch
from event_dvlt import EventDVLT,load_scene_weights,render,voxelize
from event_field import EventField
from event_depth_boundary import (ARMS, METRIC_ARMS, EventDepthBoundary, boundary_evidence, evidence, event_bins,
                                  load_temporal_boundary, restore_depth_scale, temporal_corrector)
from image_metrics import PerceptualMetrics, gray_metrics
from dvlt.common.rays import rays_to_pose
from mvsec_transfer import MVSEC_RASTER_K,calibration,flight_windows,write_gray_preview
from torch.nn import functional as F


RENDER_KEYS = ('centers', 'quats', 'scales', 'opacity', 'gray')


def image_scores(scene, query, target, perceptual, preview=None):
    intrinsics = query.new_tensor(MVSEC_RASTER_K)[None]
    image = F.avg_pool2d(render(scene, query[None], intrinsics), 5)
    if preview is not None:
        write_gray_preview(preview,image[0])
    target = target[None]
    psnr, ssim = gray_metrics(image, target)
    scores = dict(psnr=float(psnr[0]), ssim=float(ssim[0]),
                  ssim_evggs=float(gray_metrics(image, target, padded=True)[1][0]))
    if perceptual:
        scores.update(perceptual(image, target))
    return scores


def cap_scene(scene, budget):
    count = scene['opacity'].shape[1]
    if not 0 < budget <= count:
        raise ValueError('Gaussian budget must be positive and at most the scene count')
    if budget == count:
        return scene
    keep = torch.argsort(scene['opacity'][0], descending=True, stable=True)[:budget]
    keep = keep.sort().values
    return {key: scene[key][:, keep] for key in RENDER_KEYS}


@torch.inference_mode()
def main(args):
    if args.geometry_controls and (not args.known_source_intrinsics or not args.calibrated_source_control
                                   or args.geometry_only or args.boundary):
        raise ValueError('Geometry controls require predicted geometry and known/calibrated source camera arms')
    if args.preserve_boundary_scale and not args.boundary:
        raise ValueError('Scale preservation requires an external boundary checkpoint')
    if args.calibrated_source_control and (args.geometry_only or args.boundary):
        raise ValueError('The calibrated source control requires a trained render model')
    if args.input_path_control and not args.calibrated_source_control:
        raise ValueError('Input path controls require calibrated source cameras')
    if args.appearance_control and (args.geometry_only or args.boundary):
        raise ValueError('Appearance control requires a trained render model without external refinement')
    if args.depth_feature_control and not args.input_path_control:
        raise ValueError('Depth/feature controls require input path controls')
    if args.preview_dir:
        if not args.calibrated_source_control and not (args.boundary and args.known_source_intrinsics):
            raise ValueError('Render previews require known source intrinsics')
        args.preview_dir.mkdir(parents=True,exist_ok=True)
    model=EventDVLT(args.assets).cuda().eval()
    delta=torch.load(args.weights,weights_only=True)
    if args.geometry_only:
        use_field = bool(delta['config']['f3'])
        delta = delta['model']
        expected = {k for k,p in model.named_parameters() if p.requires_grad
                    and not k.startswith(('gs_head.', 'geometry_features.', 'field_features.'))
                    and k != 'log_metric_scale' and (use_field or not k.startswith('event_adapter.'))}
        if set(delta) != expected:
            raise ValueError('Checkpoint parameter set does not match the geometry evaluation mode')
        model.load_state_dict(delta,strict=False)
    else:
        render_steps,use_field = load_scene_weights(model,delta)
    training_boundary = load_temporal_boundary(delta['boundary'], 'cuda') if 'boundary' in delta else None
    if training_boundary and args.boundary:
        raise ValueError('Evaluate the embedded matched-budget model without an external boundary head')
    boundary_heads = {}
    metric_boundary = False
    if args.boundary:
        if args.geometry_only:
            raise ValueError('Boundary refinement is evaluated with Gaussian rendering')
        boundary_state = torch.load(args.boundary, weights_only=True, map_location='cpu')
        metric_boundary = 'temporal_metric' in boundary_state['model']
        if metric_boundary and not args.preserve_boundary_scale:
            raise ValueError('Metric-boundary comparisons require the original depth gauge for shape-only arms')
        for arm in (METRIC_ARMS if metric_boundary else ARMS):
            head = EventDepthBoundary().cuda().eval()
            head.load_state_dict(boundary_state['model'][arm])
            boundary_heads[arm] = head
    maps=calibration(args.calibration)
    extract=EventField(args.f3_repository,args.f3_checkpoint,4) if use_field else None
    perceptual = PerceptualMetrics("cuda") if args.lpips and not args.geometry_only else None
    rows=[]
    geometry_lookup = None
    if args.geometry_controls:
        from real_geometry import depth_lookup
        from nvs_geometry_controls import reference_controls

        if training_boundary or use_field:
            raise ValueError('This geometry comparison uses the frozen EventScape-distilled model without F³ or a boundary head')
        geometry_lookup = depth_lookup(args.calibration,480,640)
    for flight in ("indoor_flying1","indoor_flying2","indoor_flying3"):
        for start,events,(source,target),query,right,raw,*depth_reference in flight_windows(
                args.root,flight,args.count,4,extract,*maps,raw_packets=True,preview=bool(args.preview_dir),
                source_depth_lookup=geometry_lookup):
            if args.preview_dir:
                write_gray_preview(args.preview_dir/f'{flight}_{start}_target.png',target)
            vox=torch.stack([voxelize(packet) for packet in raw])[None].cuda()
            field=events[:,4:][None] if use_field else vox.new_zeros((1,2,32,96,128))
            row=dict(flight=flight,start=start,sources=[start,start+4],target=start+2,
                     source_baseline_m=float(right[:3,3].norm()),
                     query_baseline_m=float(query[:3,3].norm()))
            baseline_cos = ((right[:3,:3].trace()-1)/2).clamp(-1,1)
            row['identity_rotation_deg'] = float(baseline_cos.acos().rad2deg())
            if not args.geometry_only:
                row['query_raster_intrinsics'] = MVSEC_RASTER_K
                copy_psnr,copy_ssim = gray_metrics(source[None],target[None])
                row['source_copy_psnr'] = float(copy_psnr[0])
                row['source_copy_ssim'] = float(copy_ssim[0])
            variants = [("matched",vox,field,None,False),
                        ("zero",torch.zeros_like(vox),torch.zeros_like(field),None,False)]
            if training_boundary:
                counts = torch.stack([event_bins(packet, (480,640)) for packet in raw]).cuda()
                variants = [(key, v, f, temporal_corrector(training_boundary, counts, empty=key=='zero',
                             preserve_scale=delta.get('preserve_boundary_scale',False)),
                             delta['event_leaves']) for key, v, f, _, _ in variants]
            if boundary_heads:
                counts = torch.stack([event_bins(packet, (480,640)) for packet in raw]).cuda()
                boundary_inputs = evidence(counts)
                for arm, head in boundary_heads.items():
                    def refine(tokens, depth, confidence, head=head, features=boundary_evidence(boundary_inputs,arm),
                               arm=arm):
                        log_depth, _ = head(tokens.float(), depth, confidence, features)
                        if args.preserve_boundary_scale:
                            corrected, offset = restore_depth_scale(log_depth,depth)
                            row.setdefault('boundary_log_scale_offsets',{})[arm] = offset.tolist()
                            return corrected
                        return log_depth.exp()
                    variants.append((f'boundary_{arm}',vox,field,refine,False))
                if metric_boundary:
                    def metric_depth(tokens,depth,confidence):
                        log_depth,_ = boundary_heads['temporal_metric'](tokens.float(),depth,confidence,
                                                                         boundary_inputs['temporal'])
                        return log_depth.exp()/model.log_metric_scale.exp()
                    variants.append(('boundary_temporal_metric_meters',vox,field,metric_depth,False))
                if model.head_type == 'octree':
                    def refine_and_rank(tokens, depth, confidence):
                        log_depth, edges = boundary_heads['temporal'](
                            tokens.float(), depth, confidence, boundary_inputs['temporal'])
                        if args.preserve_boundary_scale:
                            return restore_depth_scale(log_depth,depth)[0], edges
                        return log_depth.exp(), edges
                    variants.append(('boundary_temporal_event_leaves',vox,field,refine_and_rank,True))
            cameras = None
            if args.calibrated_source_control or args.known_source_intrinsics:
                # Match the virtual left DAVIS camera used to rectify the source events.
                k = right.new_tensor([[888.8889*224/640,0,111.5],
                                      [0,888.8889*168/480,83.5],[0,0,1]])
                cameras = (k.expand(1,2,3,3),torch.stack((torch.eye(4,device=right.device),right))[None])
            if args.calibrated_source_control:
                for key,v,f,refinement,rank in tuple(variants):
                    variants.append((f'{key}_calibrated',v,f,refinement,rank))
                if not training_boundary:
                    variants.extend((key,vox.flip(1),field.flip(1),None,False)
                                    for key in ('swapped','swapped_calibrated'))
                if args.input_path_control:
                    if training_boundary:
                        raise ValueError('Input path controls require a head without boundary refinement')
                    variants.extend((
                        ('zero_appearance_calibrated',vox,field,None,False),
                        ('zero_geometry_calibrated',torch.zeros_like(vox),torch.zeros_like(field),None,False),
                    ))
                if args.depth_feature_control:
                    variants.extend((
                        ('real_depth_zero_features_calibrated',torch.zeros_like(vox),torch.zeros_like(field),None,False),
                        ('zero_depth_real_features_calibrated',vox,field,None,False),
                    ))
            if args.appearance_control:
                variants.append(('zero_appearance',vox,field,None,False))
            budget_scenes = {}
            readouts, supports = {}, {}
            appearance_geometry = {}
            depth_sources = {'real_depth_zero_features_calibrated':'matched_calibrated',
                             'zero_depth_real_features_calibrated':'zero_calibrated'}
            for key,v,f,refinement,rank_leaves in variants:
                appearance = None
                if key in ('zero_appearance','zero_appearance_calibrated'):
                    appearance = (torch.zeros_like(vox),torch.zeros_like(field))
                elif key == 'zero_geometry_calibrated':
                    appearance = (vox,field)
                if key in depth_sources:
                    appearance = (torch.zeros_like(vox),torch.zeros_like(field))
                capture_depth = args.depth_feature_control and key in depth_sources.values()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    if args.geometry_only:
                        tokens, pos, _ = model.geometry(v,f,steps=16)
                        raw = model.backbone._decode(tokens,168,224,1,2,pos)
                    else:
                        scene=model(v,f,steps=render_steps,depth_refinement=refinement,
                                    event_leaf_ranking=rank_leaves, matched_leaf_budget=bool(training_boundary),
                                    source_cameras=(cameras if key.endswith('_calibrated') else
                                                    (cameras[0],None) if args.known_source_intrinsics else None),
                                    appearance_inputs=appearance,
                                    return_geometry=capture_depth or (args.geometry_controls and key=='matched'),
                                    depth_readout=readouts.get(depth_sources.get(key)))
                if args.geometry_controls and key=='matched':
                    (source_depth, offsets), = depth_reference
                    source_depth = source_depth.masked_fill((source_depth < .1) | (source_depth > 50),0)
                    interventions, metadata = reference_controls(scene,cameras[1],source_depth[None])
                    row['geometry_reference'] = dict(depth_time_offsets_s=offsets, **metadata)
                    for control, (pose, options) in interventions.items():
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            controlled = model(vox,field,steps=render_steps,source_cameras=(cameras[0],pose),**options)
                        row[f'geometry_{control}'] = image_scores(controlled,query,target,perceptual)
                if capture_depth:
                    raw = scene['raw_geometry']
                    readouts[key] = (raw['depth'],raw['depth_conf'])
                    supports[key] = scene['centers']
                if key in depth_sources:
                    reference = supports[depth_sources[key]]
                    # CUDA reductions for confidence-weighted centers can differ in roundoff.
                    if (scene['centers'].shape != reference.shape or
                            not torch.allclose(scene['centers'],reference,rtol=1e-4,atol=1e-4)):
                        raise ValueError(f'Depth-fixed intervention changed Gaussian centers in {flight}/{start}')
                if args.appearance_control and key in ('matched','zero_appearance'):
                    for attribute in ('centers','source_depth','rotation','translation'):
                        value = scene[attribute]
                        if key == 'matched':
                            appearance_geometry[attribute] = value
                        elif (value.shape != appearance_geometry[attribute].shape or
                              not torch.allclose(value,appearance_geometry[attribute],rtol=1e-4,atol=1e-4)):
                            raise ValueError(f'Appearance intervention changed {attribute} in {flight}/{start}')
                if args.geometry_only:
                    rays = raw['rays'].float()
                    poses, _ = rays_to_pose(rays,torch.ones_like(rays[...,0]),168,224,14)
                    relative = torch.linalg.solve(poses[0,0],poses[0,1])
                    rot = relative[:3,:3].T @ right[:3,:3]
                    row[key] = dict(rotation_deg=float(((rot.trace()-1)/2).clamp(-1,1).acos().rad2deg()))
                    continue
                rot = scene["rotation"][0].T @ right[:3,:3]
                preview = (args.preview_dir/f'{flight}_{start}_{key}.png'
                           if args.preview_dir and (key in ('matched','zero','matched_calibrated','zero_calibrated',
                                                           'zero_appearance') or key.startswith('boundary_'))
                           else None)
                row[key] = image_scores(scene, query, target, perceptual,preview)
                row[key]['rotation_deg'] = float(((rot.trace()-1)/2).clamp(-1,1).acos().rad2deg())
                if 'gaussian_count' in scene:
                    row[key]['gaussian_count'] = int(scene['gaussian_count'][0])
                elif args.input_path_control:
                    row[key]['gaussian_count'] = scene['centers'].shape[1]
                if boundary_heads and key != 'zero':
                    budget_scenes[key] = {attr: scene[attr] for attr in RENDER_KEYS}
            if budget_scenes:
                budget = min(scene['opacity'].shape[1] for scene in budget_scenes.values())
                row['matched_budget'] = {
                    key: dict(gaussian_count=budget,
                              **image_scores(cap_scene(scene, budget), query, target, perceptual))
                    for key, scene in budget_scenes.items()
                }
            if args.input_path_control:
                for reference, arm in (('matched_calibrated','zero_appearance_calibrated'),
                                       ('zero_calibrated','zero_geometry_calibrated')):
                    if row[reference]['gaussian_count'] != row[arm]['gaussian_count']:
                        raise ValueError(f'Appearance intervention changed Gaussian support in {flight}/{start}')
            rows.append(row)
    args.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","calibration","assets","weights","f3_repository","f3_checkpoint","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--lpips",action="store_true")
    p.add_argument("--preview-dir",type=Path,
                   help="Score and save the first, middle and last selected window per MVSEC flight")
    p.add_argument("--count",type=int,default=24,help="Windows per flight")
    p.add_argument("--boundary",type=Path,help="Evaluate frozen depth refinement arms on the same matched windows")
    p.add_argument("--preserve-boundary-scale",action="store_true",
                   help="Center each boundary correction in the original DVLT log-depth gauge")
    p.add_argument("--geometry-only",action="store_true",help="Evaluate pose from a DSEC geometry checkpoint")
    p.add_argument("--calibrated-source-control",action="store_true",
                   help="Also compare real and zero events with identical calibrated source cameras")
    p.add_argument("--known-source-intrinsics",action="store_true",
                   help="Use virtual DAVIS intrinsics with predicted source poses in the primary comparison")
    p.add_argument("--input-path-control",action="store_true",
                   help="Independently zero geometry and direct appearance events")
    p.add_argument("--appearance-control",action="store_true",
                   help="Zero only direct appearance events under the primary predicted-pose protocol")
    p.add_argument("--depth-feature-control",action="store_true",
                   help="Cross predicted depth/confidence and recurrent features with direct appearance held at zero")
    p.add_argument("--geometry-controls",action="store_true",
                   help="Isolate source depth, depth scale, rotation and translation with the same frozen head")
    main(p.parse_args())
