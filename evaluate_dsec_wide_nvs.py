"""Evaluate frozen EPF and official EvGGS on the same wide DSEC target cameras."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import mean

import cv2
import numpy as np
import torch

from dsec_data import DSECSequence, camera_matrix, rectified_transform, resize_intrinsics
from image_metrics import PerceptualMetrics, gray_metrics, gray_photometric_oracle
from query_rasters import write_query_rasters


CHAIN_SOURCE_OFFSETS = (0,10,20,30,40,50)
CHAIN_TARGET_OFFSETS = (25,60)


def on_gpu(array):
    return torch.as_tensor(array, device='cuda', dtype=torch.float32)


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metric_readout_scores(clouds, reference_depth, poses, source_k):
    from evaluate_dsec_geometry import align_pointmap
    from evaluate_dsec_temporal_geometry import project_points
    from evaluate_eventscape_depth import depth_scores
    from dvlt.metric.pose import compute_pose_metrics

    labels = reference_depth[0]
    labelled = torch.isfinite(labels) & (labels > 0)
    common = labelled.clone()
    for cloud in clouds.values():
        depth = cloud['source_depth'][0]
        common &= torch.isfinite(depth) & (depth > 0)
    if int(common.sum()) < 16:
        raise ValueError('Insufficient shared source depth support')
    intrinsics = on_gpu(source_k).expand(2,-1,-1)
    truth = project_points(labels,poses,intrinsics,common)
    true_translation = poses[1,:3,3]
    measurements = {}
    for label, cloud in clouds.items():
        depth = cloud['source_depth'][0]
        estimate = depth[common]
        target = labels[common]
        translation = cloud['translation'][0]
        estimated_c2w = poses.new_zeros((2,4,4))
        estimated_c2w[0] = torch.eye(4,device=poses.device,dtype=poses.dtype)
        estimated_c2w[1] = estimated_c2w[0].clone()
        estimated_c2w[1,:3,:3] = cloud['rotation'][0]
        estimated_c2w[1,:3,3] = translation
        xyz = project_points(depth,estimated_c2w,intrinsics,common)
        magnitude_error = (translation.norm()-true_translation.norm()).abs()
        cosine = torch.nn.functional.cosine_similarity(translation,true_translation,dim=0)
        direction_error = cosine.clamp(-1,1).acos().rad2deg()
        aligned_error = (align_pointmap(xyz,truth)-truth).norm(dim=-1)/truth.norm(dim=-1).clamp_min(1e-8)
        metric_error = (xyz-truth).norm(dim=-1)/truth.norm(dim=-1).clamp_min(1e-8)
        rotation = compute_pose_metrics(estimated_c2w.double(),poses.double(),thresholds=(3,20,30))
        measurements[label] = dict(
            **depth_scores(estimate,target),
            unscaled_absrel=float(((estimate-target).abs()/target).mean()),
            unscaled_delta1=float((torch.maximum(estimate/target,target/estimate)<1.25).float().mean()),
            point_absrel=float(aligned_error.mean()),
            point_inlier25=float((aligned_error<.25).float().mean()),
            metric_point_absrel=float(metric_error.mean()), source_displacement_m=float(translation.norm()),
            displacement_absolute_error_m=float(magnitude_error), translation_error_m=float((translation-true_translation).norm()),
            translation_direction_error_deg=float(direction_error),
            **{f'pose_auc{a}':float(rotation[f'Auc_{a}']) for a in (3,20,30)},
        )
    return dict(metric_geometry=measurements, depth_label_pixels=labelled.sum(dim=(-2,-1)).tolist(),
                depth_scored_pixels=common.sum(dim=(-2,-1)).tolist())


def swap_predicted_geometry(model, refined, baseline, inputs, intrinsics, steps):
    """Use the same two event packets to isolate the learned geometry outputs."""
    voxel, feature, detail = inputs
    options = dict(detail_field=detail, steps=steps)
    candidate = refined(voxel, feature, source_cameras=(intrinsics, None), return_geometry=True, **options)

    def source_pose(cloud):
        fitted = cloud['fitted_c2w']
        relative = torch.linalg.solve(fitted[:, :1], fitted)
        relative[..., :3, 3] *= cloud['metric_scale']
        return relative

    original_pose, refined_pose = map(source_pose, (baseline, candidate))
    raw = baseline['raw_geometry']
    candidate_raw = candidate['raw_geometry']
    refined_depth = (candidate_raw['depth'], raw['depth_conf'])
    refined_depth_conf = (candidate_raw['depth'], candidate_raw['depth_conf'])
    variants = {
        'epf_warm_pose': (model, refined_pose, None),
        'epf_warm_depth': (model, original_pose, refined_depth),
        'epf_warm_pose_depth': (model, refined_pose, refined_depth),
        'epf_warm_pose_depth_conf': (model, refined_pose, refined_depth_conf),
        'epf_warm_pose_depth_features': (refined, refined_pose, refined_depth),
    }
    swaps = {
        label: scene_model(voxel, feature, source_cameras=(intrinsics, pose), depth_readout=depth, **options)
        for label, (scene_model, pose, depth) in variants.items()
    }
    for label, (_, pose, depth) in variants.items():
        swap = swaps[label]
        expected_depth = baseline['source_depth'] if depth is None else candidate['source_depth']
        if (not torch.equal(swap['source_depth'], expected_depth)
                or not torch.equal(swap['rotation'], pose[:, 1, :3, :3])
                or not torch.equal(swap['translation'], pose[:, 1, :3, 3])):
            raise ValueError(f'{label} did not preserve the specified source depth and pose')
    return {'epf_warm_full': candidate} | swaps


def swap_ray_layers(front, back):
    """Replace the far layer of a matched two-source two-layer ray cloud."""
    for key in ('source_depth', 'rotation', 'translation'):
        if not torch.equal(front[key], back[key]):
            raise ValueError(f'The ray-layer donors disagree on frozen {key}')
    batch, sources, height, width = front['source_depth'].shape
    front_count = sources * (height // 2) * (width // 2)
    count = front_count + sources * (height // 4) * (width // 4)
    merged = {}
    for key in ('centers', 'opacity', 'scales', 'quats', 'gray'):
        if front[key].shape != back[key].shape or front[key].shape[:2] != (batch, count):
            raise ValueError(f'The ray-layer donors disagree on the ordered {key} grid')
        merged[key] = torch.cat((front[key][:, :front_count], back[key][:, front_count:]), dim=1)
    return merged


RAY_ATTRIBUTES = (('centers',), ('scales','quats'), ('opacity',), ('gray',))


def attribute_clouds(parent, donor):
    # Both ray heads emit near then far layers in fixed source-view and grid order.
    assert parent['gray'].shape == donor['gray'].shape == (1,192000,1)
    variants = {}
    for mask in range(1,16):
        cloud = {}
        for bit, fields in enumerate(RAY_ATTRIBUTES):
            source = donor if mask & (1 << bit) else parent
            for field in fields:
                assert parent[field].shape == donor[field].shape
                cloud[field] = source[field]
        variants[f'attr_{mask:02d}'] = cloud
    return variants


def epf_renderer(args):
    from event_dvlt import EventDVLT, load_scene_weights, render, voxelize
    from event_field import EventField
    from octree_allocation import ALLOCATION_MODES
    from voxel_gaussians import FEATURE_READOUT_HEAD

    model = EventDVLT(args.assets).cuda().eval()
    baseline_weights = torch.load(args.weights, map_location='cpu', weights_only=True)
    steps, use_f3 = load_scene_weights(model, baseline_weights)
    width = baseline_weights.get('image_size', 224)
    image_size = (width * 3 // 4, width)
    ray_donor = None
    donor_path = args.ray_layer_donor or args.ray_attribute_donor
    if donor_path:
        donor_weights = torch.load(donor_path, map_location='cpu', weights_only=True)
        if args.ray_attribute_donor:
            if (width != 504 or donor_weights.get('image_size') != 504 or
                    baseline_weights.get('head') != donor_weights.get('head') or
                    donor_weights['head'] != 'ray_joint_feedback_spatial'):
                raise ValueError('Attribute swaps require matched 504 spatial ray heads')
        elif (width != 504 or donor_weights.get('image_size') != 504
                or baseline_weights.get('head') not in ('ray_joint', 'ray_joint_detail')
                or donor_weights.get('head') != 'ray_gray'
                or baseline_weights['step'] != 12000 or donor_weights['step'] != 12000):
            raise ValueError('Expected the 504 supervised foreground and gray donor terminal weights')
        trained = ('gs_head.', 'geometry_features.', 'field_features.')
        state = baseline_weights['model']
        donor = donor_weights['model']
        frozen = {key for key in state if not key.startswith(trained)}
        if frozen != {key for key in donor if not key.startswith(trained)} or any(
                not torch.equal(state[key], donor[key]) for key in frozen):
            raise ValueError('Ray-layer swaps require identical frozen geometry and metric scale')
        ray_donor = EventDVLT(args.assets).cuda().eval()
        if load_scene_weights(ray_donor, donor_weights) != (steps, use_f3):
            raise ValueError('Ray-layer swaps require the same event representation')
    if width != 224 and (args.metric_readouts or args.direction_readouts or args.geometry_swap
                         or args.feature_swap or args.pose_chain):
        raise ValueError('The geometry adapters and donors require their original 224 geometry')
    feature_donor = None
    if args.feature_swap:
        from nvs_feature_swap import feature_swap, load_swap_model

        feature_donor = load_swap_model(args.assets, baseline_weights, args.feature_swap, (steps, use_f3))
    refined = None
    if args.geometry_swap:
        refined_weights = torch.load(args.geometry_swap, map_location='cpu', weights_only=True)
        prefixes = ('gs_head.', 'geometry_features.', 'field_features.')
        frozen = {key: tensor for key, tensor in baseline_weights['model'].items()
                  if key.startswith(prefixes) or key == 'log_metric_scale'}
        if (refined_weights.get('head') != baseline_weights.get('head') or not frozen
                or any(not torch.equal(tensor, refined_weights['model'][key]) for key, tensor in frozen.items())):
            raise ValueError('Geometry swap requires the same Gaussian head, projections and scale')
        refined = EventDVLT(args.assets).cuda().eval()
        if load_scene_weights(refined, refined_weights) != (steps, use_f3):
            raise ValueError('Geometry swap requires the same recurrence and event representation')
        del refined_weights
    del baseline_weights
    audit_readout = args.report_source_geometry and model.head_type == FEATURE_READOUT_HEAD
    if audit_readout or args.leaf_allocation_study:
        from nvs_feature_swap import audit_frozen_geometry
    fields = [EventField(args.repository, args.assets / 'f3.pth', stride) for stride in (4, 8)] if use_f3 else []
    readouts = {}
    directions = {}
    chain_speed = None
    if args.metric_readouts or args.direction_readouts:
        from dsec_metric_readout import load_metric_readout

        geometry_sha256 = file_sha256(args.weights)
        for label, checkpoint in zip(('scale','constant','conditioned') if args.metric_readouts else (),
                                     args.metric_readouts or (),strict=True):
            readouts[label] = load_metric_readout(checkpoint,'cuda',label,geometry_sha256)
        for label, checkpoint in zip(('anchor','adaptive','constant') if args.direction_readouts else (),
                                     args.direction_readouts or (),strict=True):
            directions[label] = load_metric_readout(checkpoint,'cuda',label,geometry_sha256)
    if args.chain_speed is not None:
        from dsec_metric_readout import load_metric_readout

        control = load_metric_readout(args.chain_speed,'cuda','constant',file_sha256(args.weights))
        chain_speed = control.intercept[0].detach().clamp(-3,5).exp()

    def scene(packets, source_k, poses, reference_depth=None, elapsed=None, pose_chain=None):
        voxel = torch.stack([voxelize(p) for p in packets])[None].cuda()
        feature, detail = (tuple(torch.stack([encoder(p) for p in packets])[None].cuda()
                                 for encoder in fields) if fields else
                           (voxel.new_zeros((1,2,32,96,128)), voxel.new_zeros((1,2,32,240,320))))
        intrinsics = on_gpu(resize_intrinsics(source_k, (640, 480), image_size[::-1]))[None, None].expand(1, 2, -1, -1)
        clouds = {}
        metadata = {'input_image_size': list(image_size)} if width != 224 else {}
        for label, inputs, reference in (
            ('epf_predicted', (voxel, feature, detail), None),
            ('epf_reference', (voxel, feature, detail), poses[None]),
            ('epf_zero', tuple(torch.zeros_like(t) for t in (voxel, feature, detail)), None),
        ):
            x, f, detail_f = inputs
            with torch.autocast('cuda', dtype=torch.bfloat16):
                should_swap = feature_donor is not None and label != 'epf_reference'
                should_audit = audit_readout and label != 'epf_reference'
                should_reallocate = args.leaf_allocation_study and label != 'epf_reference'
                paired_donor = (ray_donor is not None and label != 'epf_reference' and
                                (not args.ray_attribute_donor or label == 'epf_predicted'))
                if paired_donor:
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(x.device)
                options = dict(detail_field=detail_f.float(), steps=steps, source_cameras=(intrinsics, reference),
                               image_size=image_size)
                clouds[label] = model(x.float(), f.float(), **options,
                                      return_geometry=should_swap or should_audit or should_reallocate or (
                                          (args.geometry_controls or refined is not None) and label == 'epf_predicted'))
                if paired_donor:
                    primary = clouds[label]
                    with torch.random.fork_rng(devices=[x.device]):
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(cuda_rng, x.device)
                        donor_cloud = ray_donor(x.float(), f.float(), **options)
                    if args.ray_attribute_donor:
                        clouds.update(attribute_clouds(primary, donor_cloud))
                    else:
                        clouds[f'{label}_gray'] = donor_cloud
                        clouds[f'{label}_supervised_front'] = swap_ray_layers(primary, donor_cloud)
                        clouds[f'{label}_gray_front'] = swap_ray_layers(donor_cloud, primary)
                if should_swap:
                    swapped, audit = feature_swap(model, feature_donor, clouds[label], x.float(), f.float(), options)
                    clouds[f'{label}_features'] = swapped
                    metadata.setdefault('feature_swap', {})[label] = audit
                if should_audit:
                    original = model(x.float(), f.float(), **options, return_geometry=True,
                                     gaussian_features=lambda features, _: features)
                    metadata.setdefault('feature_readout_audit', {})[label] = audit_frozen_geometry(
                        original, clouds[label])
                if should_reallocate:
                    for mode in ALLOCATION_MODES:
                        candidate = model(x.float(), f.float(), **options, return_geometry=True,
                                          leaf_allocation=mode)
                        name = f'{label}_{mode}'
                        audit = audit_frozen_geometry(clouds[label], candidate, preserve_centers=label == 'epf_zero')
                        audit['exchanges'] = candidate['leaf_exchanges'][0].tolist()
                        metadata.setdefault('allocation', {})[name] = audit
                        clouds[name] = candidate
        if feature_donor is not None:
            metadata.update(metric_readout_scores(
                {label: clouds[label] for label in ('epf_predicted', 'epf_predicted_features')},
                reference_depth, poses, source_k))
        if args.report_source_geometry:
            metadata.update(metric_readout_scores({'epf_predicted': clouds['epf_predicted']},
                                                  reference_depth, poses, source_k))
        if args.geometry_controls:
            from nvs_geometry_controls import reference_controls

            variants, source_controls = reference_controls(clouds['epf_predicted'], poses[None], reference_depth)
            metadata.update(source_controls)
            for label, (pose, options) in variants.items():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    clouds[f'epf_{label}'] = model(voxel.float(), feature.float(), detail_field=detail.float(),
                                                   steps=steps, source_cameras=(intrinsics, pose), image_size=image_size, **options)
        if refined is not None:
            original = clouds['epf_predicted']
            inputs = (voxel.float(), feature.float(), detail.float())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                swaps = swap_predicted_geometry(model, refined, original, inputs, intrinsics, steps)
            clouds.update(swaps)
            metadata.update(metric_readout_scores({'epf_predicted': original} | swaps,
                                                  reference_depth, poses, source_k))
        duration = voxel.new_tensor([elapsed]) if readouts or directions else None
        if readouts:
            for label, readout in readouts.items():
                components = ('both','translation','depth','zero') if label=='conditioned' else ('both',)
                for component in components:
                    def adjust(events, depth, confidence, relative):
                        with torch.autocast('cuda',enabled=False):
                            correction = 'both' if component=='zero' else component
                            return readout.apply_geometry(events,depth,confidence,relative,duration,correction)

                    x,f,detail_f = (tuple(torch.zeros_like(t) for t in (voxel,feature,detail))
                                    if component=='zero' else (voxel,feature,detail))
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        clouds[f'epf_metric_{label}_{component}'] = model(
                            x.float(),f.float(),detail_field=detail_f.float(),steps=steps,
                            source_cameras=(intrinsics,None),metric_readout=adjust)
        if directions:
            for label in ('anchor','adaptive'):
                for calibrated_speed in (False,True):
                    def adjust(events, depth, confidence, relative):
                        speed = directions['constant'] if calibrated_speed else None
                        with torch.autocast('cuda',enabled=False):
                            return directions[label].apply_geometry(events,depth,confidence,relative,duration,speed)

                    suffix = 'speed' if calibrated_speed else 'only'
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        clouds[f'epf_direction_{label}_{suffix}'] = model(
                            voxel.float(),feature.float(),detail_field=detail.float(),steps=steps,
                            source_cameras=(intrinsics,None),metric_readout=adjust)
        if reference_depth is not None and (readouts or directions):
            selected = {label:cloud for label,cloud in clouds.items()
                        if label=='epf_predicted' or (label.startswith(('epf_metric_','epf_direction_'))
                                                       and not label.endswith('_zero'))}
            metadata.update(metric_readout_scores(selected,reference_depth,poses,source_k))
        if pose_chain is not None:
            initial = clouds['epf_predicted']
            base_magnitude = initial['translation'][0].norm()
            magnitudes = {'predicted_scale':base_magnitude,'shared_speed':chain_speed*elapsed}
            source_motion = {}
            for arm in ('direct_six','chain_four'):
                candidates = pose_chain['arms'][arm]
                if 'error' in candidates:
                    for name in magnitudes:
                        label = f'epf_{arm}_{name}'
                        clouds[label] = initial
                        source_motion[label] = dict(fallback=candidates['error'])
                    continue
                estimate = on_gpu(np.asarray(candidates['event_c2w'])[[0,-1]])
                direction = torch.nn.functional.normalize(estimate[1,:3,3],dim=0)
                for name, magnitude in magnitudes.items():
                    relative = estimate.clone()
                    relative[1,:3,3] = direction*magnitude
                    label = f'epf_{arm}_{name}'
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        cloud = model(voxel.float(),feature.float(),detail_field=detail.float(),steps=steps,
                                      source_cameras=(intrinsics,relative[None]))
                    if not torch.equal(cloud['source_depth'],initial['source_depth']):
                        raise ValueError('Fixed source packets must yield the same source depth for every pose')
                    clouds[label] = cloud
                    source_motion[label] = dict(magnitude_m=float(magnitude),translation_m=relative[1,:3,3].tolist(),
                                                rotation=relative[1,:3,:3].tolist())
            metadata['pose_chain'] = dict(input_frames=pose_chain['frames'],timestamps_us=pose_chain['timestamps_us'],
                                          base_magnitude_m=float(base_magnitude),shared_speed_m_per_s=float(chain_speed),
                                          source_motion=source_motion)

        def views(query, k):
            if args.report_coverage:
                pairs = {label: render(cloud, query[None], k[None], return_alpha=True)
                         for label, cloud in clouds.items()}
                views.alpha = {key: v[1] for key, v in pairs.items()}
                return {key: v[0].clamp(0, 1) for key, v in pairs.items()}
            return {label: render(cloud, query[None], k[None]).clamp(0, 1) for label, cloud in clouds.items()}

        return views, metadata

    return scene


def evggs_renderer(args):
    from evaluate_evggs import camera_batch, event_input

    sys.path.insert(0, str(args.repository))
    sys.argv = [sys.argv[0]]
    os.chdir(args.repository)
    if 'int' not in np.__dict__:
        np.int = int  # Upstream voxelizer uses the pre-1.24 alias.
    from lib.dataset.Ev3D import ReadEventFromH5
    from lib.network import EventGaussian
    from lib.renderer import depth2pc, pts2render

    loader = ReadEventFromH5.__new__(ReadEventFromH5)
    loader.H, loader.W = 480, 640
    model = EventGaussian().cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True)['network'])

    def scene(packets, source_k, poses, reference_depth=None, elapsed=None, pose_chain=None):
        inputs = {}
        k = on_gpu(source_k)
        k[:2, 2] += .5
        for packet, frame, voxel in zip(packets, ('leframe', 'reframe'), ('left_voxel', 'right_voxel'), strict=True):
            inputs[frame], inputs[voxel] = event_input(packet, loader, slice(None))
        cloud = model(inputs)
        for key, pose in zip(('lview', 'rview'), poses, strict=True):
            cloud[key]['pts'] = depth2pc(cloud[key]['depth'], torch.linalg.inv(pose[None]), k[None])

        def views(query, k):
            cloud['target'] = camera_batch(k, query, 480, 640, 200.)
            return {'evggs': pts2render(cloud, [0., 0., 0.])[:, 0].clamp(0, 1)}

        return views, {}

    return scene


@torch.inference_mode()
def evaluate(args):
    manifest = json.loads(args.cameras.read_text())
    if args.ray_layer_donor or args.ray_attribute_donor:
        validation = {name for name, seq in manifest['sequences'].items() if seq['used_as_validation']}
        if (not args.sequences or set(args.sequences) != validation or args.target_offsets
                or args.per_sequence is not None or args.event_window_us is not None
                or args.second_source_offset is not None):
            raise ValueError('Ray-layer swaps are defined on the unmodified fixed Zurich validation cohort')
    chain = None
    target_offsets = args.target_offsets or manifest['target_offsets']
    event_window_us = args.event_window_us or manifest['event_window_us']
    if args.pose_chain:
        report = json.loads(args.pose_chain.read_text())
        if report['weights_sha256'] != file_sha256(args.weights):
            raise ValueError('Pose-chain artifact has different frozen geometry weights')
        chain = {(row['sequence'],row['frames'][0]):row for row in report['rows'] if row['split']==args.chain_split}
        is_validation = args.chain_split=='validation'
        expected = {(name,window['frames'][0]) for name,sequence in manifest['sequences'].items()
                    if sequence['used_as_validation']==is_validation for window in sequence['windows']}
        target_offsets = CHAIN_TARGET_OFFSETS
        if not chain or set(chain)!=expected or not set(target_offsets).issubset(manifest['target_offsets']):
            raise ValueError('Expected the complete selected cohort and matching target times')
    build = epf_renderer(args) if args.method == 'epf' else evggs_renderer(args)
    if args.report_coverage and args.method != 'epf':
        raise ValueError('Coverage requires EPF renderer')
    if args.save_alpha_rasters and not (args.report_coverage and args.save_query_rasters):
        raise ValueError('Alpha export requires coverage reporting and query raster export')
    perceptual = PerceptualMetrics('cuda')
    rows = []
    if args.save_query_rasters:
        args.save_query_rasters.mkdir()
    offsets = manifest['source_offsets']
    if offsets != [0, 50]:
        raise ValueError('Expected the original 50-frame camera manifest')
    if args.second_source_offset is not None:
        offsets = [0, args.second_source_offset]
    if set(offsets) & set(target_offsets):
        raise ValueError('A source frame cannot also be a query')
    for name, sequence in manifest['sequences'].items():
        if args.sequences and name not in args.sequences:
            continue
        if chain is not None and sequence['used_as_validation']!=(args.chain_split=='validation'):
            continue
        with closing(DSECSequence(args.root, name, window_us=event_window_us, monocular=True)) as source:
            intrinsics = source.calib['intrinsics']
            event_k = camera_matrix(intrinsics['camRect0']['camera_matrix'])
            rgb_cal = intrinsics['camRect1']
            rgb_k = on_gpu(resize_intrinsics(camera_matrix(rgb_cal['camera_matrix']),
                                             rgb_cal['resolution'], (640, 480)))
            rgb_k[:2, 2] += .5
            event_from_rgb = on_gpu(np.linalg.inv(rectified_transform(source.calib, 1, 0)))
            for span in sequence['windows'][:args.per_sequence]:
                frames = span['frames']
                if max(*offsets, *target_offsets) >= len(frames):
                    raise ValueError(f'Source or target offset exceeds available cameras in {name}/{frames[0]}')
                packets = [source.packet(0, frames[o]) for o in offsets]
                if args.second_source_offset is not None:
                    if any(not packet.shape[1] or packet[2].min() < -event_window_us or packet[2].max() >= 0
                           for packet in packets):
                        raise ValueError(f'Invalid source event interval in {name}/{frames[0]}')
                event_poses = on_gpu(np.asarray(span['event_c2w'])[offsets])
                reference_depth = None
                if (args.geometry_controls or args.metric_readouts or args.direction_readouts
                        or args.geometry_swap or args.feature_swap or args.report_source_geometry):
                    from evaluate_dsec_temporal_geometry import reference_depth as read_depth

                    reference_depth = on_gpu(np.stack([read_depth(source,frames[o]) for o in offsets]))[None]
                    reference_depth.masked_fill_((reference_depth < .1) | (reference_depth > 50), 0)
                times = source.times[[frames[o] for o in offsets]]
                elapsed = (int(times[1])-int(times[0]))*1e-6
                pose_chain = None
                if chain is not None:
                    pose_chain = chain[name,frames[0]]
                    pose_frames = [frames[i] for i in CHAIN_SOURCE_OFFSETS]
                    pose_times = source.times[pose_frames]
                    if pose_chain['frames']!=pose_frames or pose_chain['timestamps_us']!=pose_times.tolist():
                        raise ValueError(f'Pose-chain source times changed at {name}/{frames[0]}')
                    if np.abs(pose_times[:,None]-source.times[[frames[i] for i in target_offsets]]).min() < manifest['event_window_us']:
                        raise ValueError(f'Pose-source events overlap a query time at {name}/{frames[0]}')
                views, metadata = build(packets, event_k, event_poses, reference_depth, elapsed, pose_chain)
                source_displacement = span['source_displacement_m']
                if args.second_source_offset is not None:
                    source_displacement = float((event_poses[1,:3,3]-event_poses[0,:3,3]).norm())
                    metadata.update(source_elapsed_seconds=elapsed,source_event_counts=[packet.shape[1] for packet in packets])
                for offset in target_offsets:
                    index = frames[offset]
                    target_path = source.root / f'images/left/rectified/{index:06}.png'
                    gray = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
                    target = on_gpu(cv2.resize(gray, (640, 480), interpolation=cv2.INTER_AREA))[None] / 255
                    query = event_from_rgb @ on_gpu(span['rgb_c2w'][offset])
                    scores = {}
                    images = views(query, rgb_k)
                    for label, prediction in images.items():
                        psnr, ssim = gray_metrics(prediction, target)
                        scores[label] = dict(psnr=float(psnr[0]), ssim=float(ssim[0]), **perceptual(prediction, target))
                        if args.report_coverage:
                            alpha = views.alpha[label]
                            low = alpha < .5
                            error = (prediction - target).square()
                            if args.ray_attribute_donor:
                                common = (views.alpha['epf_predicted'] >= .5) & (views.alpha['attr_15'] >= .5)
                                scores[label]['common_mse_contribution'] = float((error * common).mean())
                            scores[label].update(mean_alpha=float(alpha.mean()), low_fraction=float(low.float().mean()),
                                                 low_mse=float((error * low).mean()),
                                                 covered_mse=float((error * ~low).mean()))
                    photometry = {}
                    if args.photometric_oracle:
                        labels = [label for label in ('epf_predicted', 'epf_reference', 'epf_zero') if label in images]
                        photometry['target_fitted_photometry'] = {
                            label: {stat: float(value[0]) for stat, value in
                                    gray_photometric_oracle(images[label], target).items()}
                            for label in labels
                        }
                    row = dict(sequence=name, sources=[frames[o] for o in offsets], target=index,
                               target_offset=offset, source_displacement_m=source_displacement,
                               scores=scores, **metadata, **photometry)
                    if args.save_query_rasters:
                        rasters = {'target': target, **images}
                        if args.save_alpha_rasters:
                            rasters.update({f'{key}_alpha': value for key, value in views.alpha.items()})
                        row['query_rasters'] = write_query_rasters(
                            args.save_query_rasters, f'{name}__{frames[0]:06d}__{index:06d}',
                            rasters)
                    rows.append(row)
                    if args.preview and len(rows) == 1:
                        panel = torch.cat([target[0], *(img[0] for img in images.values())], dim=-1)
                        if not cv2.imwrite(str(args.preview), panel.mul(255).round().byte().cpu().numpy()):
                            raise OSError(f'Cannot write {args.preview}')
        print(name, len(rows), 'scored target views', flush=True)
    if not rows:
        raise ValueError('No target views evaluated')
    metrics = {label: {metric: mean(row['scores'][label][metric] for row in rows) for metric in values}
               for label, values in rows[0]['scores'].items()}
    report = dict(method=args.method, weights_sha256=file_sha256(args.weights),
                  camera_manifest_sha256=file_sha256(args.cameras),metrics=metrics,results=rows)
    if args.event_window_us is not None:
        report['event_window_us'] = event_window_us
    if args.second_source_offset is not None:
        report['gaussian_input_offsets'] = offsets
    if args.target_offsets is not None:
        report['target_offsets'] = target_offsets
    if args.metric_readouts:
        report['metric_readouts_sha256'] = {arm:file_sha256(path) for arm,path in
                                            zip(('scale','constant','conditioned'),args.metric_readouts,strict=True)}
    if args.direction_readouts:
        report['direction_readouts_sha256'] = {arm:file_sha256(path) for arm,path in
                                               zip(('anchor','adaptive','constant'),args.direction_readouts,strict=True)}
    if args.pose_chain:
        report.update(pose_chain_sha256=file_sha256(args.pose_chain),speed_readout_sha256=file_sha256(args.chain_speed),
                      pose_input_offsets=CHAIN_SOURCE_OFFSETS,gaussian_input_offsets=offsets,
                      target_offsets=target_offsets,event_window_us=manifest['event_window_us'],pose_chain_split=args.chain_split)
    if args.geometry_swap:
        report['geometry_swap_sha256'] = file_sha256(args.geometry_swap)
    if args.feature_swap:
        report['feature_swap_sha256'] = file_sha256(args.feature_swap)
    if args.ray_attribute_donor:
        report['ray_attribute_donor_sha256'] = file_sha256(args.ray_attribute_donor)
        report['attribute_groups'] = RAY_ATTRIBUTES
    if args.ray_layer_donor:
        report['ray_layer_donor_sha256'] = file_sha256(args.ray_layer_donor)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('epf', 'evggs'))
    for name in ('root', 'cameras', 'repository', 'weights', 'out'):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--sequences', nargs='+')
    parser.add_argument('--per-sequence', type=int)
    parser.add_argument('--target-offsets', type=int, nargs='+',
                        help='Use other query frames in the same frozen camera manifest')
    parser.add_argument('--second-source-offset', type=int,
                        help='Use this second source offset without changing the fixed query cameras')
    parser.add_argument('--event-window-us', type=int,
                        help='Use a different preceding event duration on the same camera queries')

    parser.add_argument('--preview', type=lambda s: Path(s).resolve())
    parser.add_argument('--save-query-rasters', type=Path,
                        help='Directory for lossless grayscale arrays used to score each query')
    parser.add_argument('--photometric-oracle', action='store_true',
                        help='Report target-fitted brightness controls separately from raw NVS metrics')
    parser.add_argument('--geometry-controls', action='store_true',
                        help='Also isolate pose components, source depth and source depth scale')
    parser.add_argument('--report-coverage', action='store_true', help='Report EPF alpha and split total MSE at alpha 0.5')
    parser.add_argument('--save-alpha-rasters', action='store_true', help='Include EPF alpha in the lossless query arrays')
    parser.add_argument('--report-source-geometry', action='store_true',
                        help='Score predicted source depth, point map and relative pose on fixed labels')
    readouts = parser.add_mutually_exclusive_group()
    readouts.add_argument('--metric-readouts',nargs=3,type=Path,metavar=('SCALE','CONSTANT','CONDITIONED'),
                          help='Evaluate learned metric corrections using frozen EPF')
    readouts.add_argument('--direction-readouts',nargs=3,type=Path,metavar=('ANCHOR','ADAPTIVE','CONSTANT_SPEED'),
                          help='Evaluate learned direction correction with optionally calibrated speed')
    readouts.add_argument('--geometry-swap', type=Path,
                          help='Swap event-only pose and depth from a second frozen scene checkpoint')
    readouts.add_argument('--ray-attribute-donor', type=Path, help='Evaluate every subset of four Gaussian attribute groups on fixed Zurich queries')
    readouts.add_argument('--ray-layer-donor', type=Path,
                          help='Swap 504 foreground and far layers on the fixed Zurich validation queries')
    readouts.add_argument('--feature-swap', type=Path,
                          help='Replace only the recurrent DVLT features consumed by the frozen Gaussian head')
    readouts.add_argument('--leaf-allocation-study', action='store_true',
                          help='Compare budget-matched activity and temporal-entropy leaf allocation')
    readouts.add_argument('--pose-chain',type=Path,help='Use six-input direct and chained poses')
    parser.add_argument('--chain-split',choices=('validation','strict_holdout'),default='validation')
    parser.add_argument('--chain-speed',type=Path,help='Use the same training-only speed readout for both six-input arms')
    args = parser.parse_args()
    if args.target_offsets is not None and (min(args.target_offsets)<=0
            or len(set(args.target_offsets))!=len(args.target_offsets) or args.pose_chain):
        parser.error('Target-offset overrides must be positive and unique and cannot reuse a pose chain')
    if args.second_source_offset is not None and (args.second_source_offset <= 0 or args.pose_chain):
        parser.error('A source-offset override must be positive and cannot reuse a pose-chain estimate')
    if args.event_window_us is not None and (args.event_window_us <= 0 or args.pose_chain):
        parser.error('An event-window override must be positive and cannot reuse a pose-chain estimate')

    if args.method == 'epf' and args.assets is None:
        parser.error('EPF requires --assets')
    if (args.geometry_controls or args.metric_readouts or args.direction_readouts or args.pose_chain
            or args.geometry_swap or args.feature_swap or args.report_source_geometry
            or args.leaf_allocation_study or args.ray_layer_donor or args.ray_attribute_donor) and args.method != 'epf':
        parser.error('Geometry controls apply to EPF only')
    if (args.chain_speed is None) != (args.pose_chain is None):
        parser.error('--pose-chain and --chain-speed must be used together')
    args.out.write_text(json.dumps(evaluate(args), indent=2, allow_nan=False) + '\n')
