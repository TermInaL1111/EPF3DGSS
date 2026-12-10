"""Train a grayscale Gaussian head with a frozen geometry backbone."""
import argparse
from contextlib import ExitStack, closing
from functools import lru_cache
import fcntl
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dsec_data import DSECSequence, resize_intrinsics, stereo_supervision
from depth_gauge import ARMS as DEPTH_GAUGE_ARMS, DepthGauge
from evaluate_eventscape_depth import depth_scores
from event_contrast import normalized_contrast_loss, signed_event_counts
from event_depth_boundary import (METRIC_ARMS, event_bins, load_temporal_boundary,
                                  metric_boundary_refinements, temporal_corrector)
from event_dvlt import EventDVLT, load_rgb, load_scene_weights, render, voxelize
from event_field import EventField
from image_metrics import PerceptualMetrics, gray_metrics, gray_photometric_oracle, masked_source_raster_metrics
from query_rasters import write_query_rasters
from octree_allocation import ALLOCATION_MODES
from ray_gaussians import DETAIL_HEAD, FEEDBACK_HEADS, GRAY_HEADS, LAYER_HEADS, RAY_HEADS
from voxel_gaussians import (EVENT_APPEARANCE_HEAD, FEATURE_READOUT_HEAD, FREQUENCY_HEAD, FREQUENCY_RESIDUAL_HEAD, LEAF_POSITION_HEAD,
                             MULTISCALE_FREQUENCY_HEAD, PIXEL_ATTRIBUTES_HEAD, SOURCE_RASTER_HEAD, SPARSE_CONTEXT_HEAD,
                             SUBPIXEL_HEAD, SURFACE_SUBPIXEL_HEAD,
                             VISIBILITY_HEADS)



def gradient_pyramid_loss(prediction, target):
    losses = []
    residual = (prediction-target).float()[:,None]
    for stride in (1, 2, 4):
        values = F.avg_pool2d(residual,stride) if stride>1 else residual
        losses.append(.5*(values.diff(dim=-1).abs().mean()+values.diff(dim=-2).abs().mean()))
    return torch.stack(losses).mean()


def render_attribute_controls(cloud, query, intrinsics, target):
    """Intervene on color and footprint independently, holding centers and opacity fixed."""
    centers = cloud['centers'].float()
    transform = torch.linalg.inv(query.float())
    camera = centers @ transform[:, :3, :3].transpose(1, 2) + transform[:, None, :3, 3]
    projected = camera @ intrinsics.float().transpose(1, 2)
    pixels = projected[..., :2] / projected[..., 2:].clamp_min(1e-6)
    height, width = target.shape[-2:]
    limits = pixels.new_tensor((width, height))
    visible = (camera[..., 2] > 0) & ((pixels >= 0) & (pixels < limits)).all(-1)
    grid = (pixels / limits * 2 - 1).unsqueeze(1)
    sampled = F.grid_sample(target[:, None], grid, align_corners=False,
                            padding_mode='border')[:, 0, 0, :, None]
    colors = torch.where(visible[..., None], sampled, cloud['gray'])
    scaled = {**cloud, 'scales': cloud['scales'] * 0.5}
    return {
        'target_color': render({**cloud, 'gray': colors}, query, intrinsics),
        'half_scale': render(scaled, query, intrinsics),
        'target_color_half_scale': render({**scaled, 'gray': colors}, query, intrinsics),
    }


def ray_view_controls(cloud, query, intrinsics, source_intrinsics, source_poses, source_gray, valid_gray):
    """Render one source at a time and replace only the colors with supported source labels."""
    height, width = source_gray.shape[-2:]
    views = len(source_poses)
    layers = ((height // 2) * (width // 2), (height // 4) * (width // 4))
    assert cloud['centers'].shape[1] == views * sum(layers)
    ownership = torch.cat([
        torch.arange(views, device=query.device).repeat_interleave(count) for count in layers
    ])
    positions = source_poses[ownership]
    local = (positions[:, :3, :3].transpose(1, 2) @
             (cloud['centers'][0].float() - positions[:, :3, 3]).unsqueeze(-1)).squeeze(-1)
    projected = (source_intrinsics[ownership] @ local.unsqueeze(-1)).squeeze(-1)
    pixels = projected[:, :2] / projected[:, 2:3].clamp_min(1e-6)
    limits = projected.new_tensor((width, height))
    coordinates = (pixels + .5) / limits * 2 - 1
    colors = cloud['gray'].clone()
    labeled = 0
    for view in range(views):
        owned = ownership == view
        grid = coordinates[owned][None, None]
        samples = F.grid_sample(source_gray[None, view:view+1], grid, align_corners=False)[0, 0, 0]
        support = F.grid_sample(valid_gray[None, view:view+1].float(), grid, align_corners=False)[0, 0, 0]
        observed = (support > .999) & (local[owned, 2] > 0)
        colors[0, owned, 0] = torch.where(observed, samples, colors[0, owned, 0])
        labeled += int(observed.sum())
    variants = {'aligned_source_color': {**cloud, 'gray': colors},
                'half_axes': {**cloud, 'scales': cloud['scales'] * .5}}
    for view in range(views):
        variants[f'source_{view}'] = {**cloud, 'opacity': cloud['opacity'] * (ownership == view)}
    images, coverage = {}, {}
    for key, variant in variants.items():
        images[key], alpha = render(variant, query, intrinsics, return_alpha=True)
        coverage[key] = float((alpha >= .5).float().mean())
    return images, coverage, labeled / len(ownership)


def sample_source_color(centers, source_poses, intrinsics, source_gray):
    """Sample source gray only where the predicted centers pass a source-view depth test."""
    height, width = source_gray.shape[-2:]
    centers = centers.float()
    poses = source_poses.float()
    camera = (centers[None] - poses[:, None, :3, 3]) @ poses[:, :3, :3]
    pix = camera @ intrinsics.float().T
    coordinates = pix[..., :2] / pix[..., 2:].clamp_min(1e-6)
    limits = coordinates.new_tensor((width, height))
    z = camera[..., 2]
    valid = (z > 0) & ((coordinates >= 0) & (coordinates < limits)).all(-1)
    x, y = coordinates.long().unbind(-1)
    index = y.clamp(0, height-1) * width + x.clamp(0,width-1)
    z_buffer = z.new_full((len(poses), height*width), torch.inf)
    z_buffer.scatter_reduce_(1, index, z.masked_fill(~valid,torch.inf), reduce='amin')
    closest = z_buffer.gather(1,index)
    visible = valid & (z - closest <= .02 * z)
    grid = (coordinates / limits * 2 - 1).unsqueeze(1)
    samples = F.grid_sample(source_gray[:, None],grid,align_corners=False,
                            padding_mode='border')[:, 0, 0]
    count = visible.sum(0)
    color = (samples * visible).sum(0) / count.clamp_min(1)
    return color, count > 0


def source_color_control(cloud, source_poses, intrinsics, source_gray):
    color, visible = sample_source_color(cloud['centers'][0],source_poses,intrinsics,source_gray)
    fallback = cloud['gray'][0,:,0]
    return {**cloud, 'gray': torch.where(visible,color,fallback)[None,:,None]}


def restore_source_contrast(color, appearance, visible):
    """Match EPF tone statistics over the sampled centers without observing targets."""
    reference, proposed = appearance[visible], color[visible]
    if len(proposed) < 2:
        return appearance
    normalized = (proposed-proposed.mean()) / proposed.std(unbiased=False).clamp_min(1e-4)
    matched = reference.mean() + normalized * reference.std(unbiased=False)
    return appearance.masked_scatter(visible,matched.clamp(0,1))


def geometry_audit(cloud, depth, intrinsics, poses, query, query_k):
    estimate = cloud['source_depth']
    valid = (depth > 0) & torch.isfinite(estimate) & (estimate > 0)
    predicted, reference = estimate[valid], depth[valid]
    if not len(reference):
        raise ValueError('No common source depth support')
    aligned = depth_scores(predicted,reference)
    fitted_k, fitted_pose = cloud['fitted_intrinsics'], cloud['fitted_c2w']
    rays = cloud['raw_geometry']['rays'][...,:3].float()
    height,width = rays.shape[-3:-1]
    y,x = torch.meshgrid(torch.arange(height,device=rays.device),torch.arange(width,device=rays.device),indexing='ij')
    pixels = torch.stack((x,y,torch.ones_like(x)),-1).float()
    reference_rays = (pixels.flatten(0,1) @ torch.linalg.inv(intrinsics).transpose(-1,-2)).reshape_as(rays)
    local_rays = (rays.flatten(2,3) @ fitted_pose[...,:3,:3]).reshape_as(rays)
    angle = F.cosine_similarity(local_rays,reference_rays,dim=-1).clamp(-1,1).acos().rad2deg()
    h,w = depth.shape[-2:]
    y,x = torch.meshgrid(torch.arange(h,device=rays.device),torch.arange(w,device=rays.device),indexing='ij')
    sensor_pixels = torch.stack(((x+.5)*width/w-.5,(y+.5)*height/h-.5,torch.ones_like(x)),-1).float()
    source_rays = sensor_pixels.flatten(0,1) @ torch.linalg.inv(intrinsics).transpose(-1,-2)
    target_from_source = torch.linalg.solve(query[:,None],poses)
    def project(z):
        local = source_rays*z.flatten(2)[...,None]
        target = local @ target_from_source[...,:3,:3].transpose(-1,-2) + target_from_source[...,:3,3].unsqueeze(-2)
        projected = target @ query_k[:,None].transpose(-1,-2)
        return projected[...,:2]/projected[...,2:].clamp_min(1e-6), projected[...,2]
    estimated_px, estimated_z = project(estimate)
    reference_px, reference_z = project(depth)
    shared = valid.flatten(2) & (estimated_z>0) & (reference_z>0)
    shared &= ((reference_px>=0)&(reference_px<reference_px.new_tensor([w,h]))).all(-1)
    error_px = (estimated_px-reference_px).norm(dim=-1)[shared]
    fitted_relative = torch.linalg.solve(fitted_pose[:,0],fitted_pose[:,1])
    rotation = fitted_relative[:,:3,:3].transpose(-1,-2) @ poses[:,1,:3,:3]
    rotation_cos = ((rotation.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
    offset = fitted_relative[:,:3,3] * cloud['metric_scale']
    reference_offset = poses[:,1,:3,3]
    return dict(
        source_depth_fraction=float(valid.float().mean()),
        metric_depth_absrel=float(((predicted-reference).abs()/reference).mean()),
        aligned_depth_absrel=aligned['absrel'], reference_depth_scale=aligned['scale'],
        focal_x_ratio=float((fitted_k[...,0,0]/intrinsics[...,0,0]).mean()),
        focal_y_ratio=float((fitted_k[...,1,1]/intrinsics[...,1,1]).mean()),
        principal_point_error_px=float((fitted_k[...,:2,2]-intrinsics[...,:2,2]).norm(dim=-1).mean()),
        local_ray_angle_deg=float(angle.mean()),
        rotation_error_deg=float(rotation_cos.acos().rad2deg().mean()),
        translation_error_m=float((offset-reference_offset).norm(dim=-1).mean()),
        depth_reprojection_px=float(error_px.mean()) if len(error_px) else None,
    )


def rgb_appearance_loss(teacher, source_gray, source_rgb, image_size=(168, 224)):
    """Match the frozen DVLT image encoder on paired source-camera images."""
    rgb = source_rgb.permute(0, 3, 1, 2)[None].float() / 255
    rgb = F.interpolate(rgb[0], image_size, mode='area')[None]
    render_rgb = F.interpolate(source_gray[:, None], image_size, mode='area')
    render_rgb = render_rgb.expand(-1, 3, -1, -1)[None]
    with torch.autocast(source_gray.device.type, dtype=torch.bfloat16):
        with torch.no_grad():
            target_tokens = teacher._encode_images(rgb)
        predicted_tokens = teacher._encode_images(render_rgb)
    return (1 - F.cosine_similarity(predicted_tokens.float(), target_tokens.float(), dim=-1)).mean()


def run(args, data, checkpoint, test, dsec_train=()):
    image_size = (args.image_size * 3 // 4, args.image_size)
    model = EventDVLT(args.assets).cuda().eval()
    feature_donor = None
    gauge_training = args.depth_gauge_training
    weights = checkpoint['model']
    geometry_names = {n for n,p in model.named_parameters() if p.requires_grad
                      and not n.startswith(('gs_head.', 'field_features.', 'geometry_features.'))
                      and n != 'log_metric_scale'}
    use_field = bool(checkpoint['config']['f3'])
    expected = geometry_names if use_field else {n for n in geometry_names if not n.startswith('event_adapter.')}
    if set(weights) != expected:
        raise ValueError('Unexpected parameters in distilled geometry checkpoint')
    model.load_state_dict(weights, strict=False)
    model.configure_head(args.head)
    if args.init_head:
        previous = torch.load(args.init_head,map_location='cpu',weights_only=True)
        if args.feature_swap:
            from nvs_feature_swap import feature_swap, load_swap_model

            feature_donor = load_swap_model(args.assets, previous, args.feature_swap, (16, use_field))
        shared_pixel_head = previous.get('head') == 'octree_pixel' and args.head in VISIBILITY_HEADS
        adapter = {FREQUENCY_HEAD: 'gs_head.color_frequency.',
                   FREQUENCY_RESIDUAL_HEAD: 'gs_head.color_residual.',
                   LEAF_POSITION_HEAD: 'gs_head.leaf_position.',
                   SUBPIXEL_HEAD: 'gs_head.subpixel.',
                   SURFACE_SUBPIXEL_HEAD: 'gs_head.subpixel.',
                   MULTISCALE_FREQUENCY_HEAD: 'gs_head.multiscale_frequency.',
                   FEATURE_READOUT_HEAD: 'gs_head.feature_residual.',
                   SOURCE_RASTER_HEAD: 'gs_head.source_raster.',
                   PIXEL_ATTRIBUTES_HEAD: ('gs_head.depth_features.', 'gs_head.fusion_score.'),
                   SPARSE_CONTEXT_HEAD: 'gs_head.neighborhood.',
                   EVENT_APPEARANCE_HEAD: 'gs_head.event_appearance.'}.get(args.head)
        add_adapter = adapter is not None and previous.get('head') in ('octree_pixel', 'octree_pixel_visibility_only')
        if args.head in FEEDBACK_HEADS and previous.get('head') == 'ray_joint':
            adapter = 'gs_head.coarse_feedback.'
            add_adapter = True
        if ((previous.get('head') != args.head and not (shared_pixel_head or add_adapter)) or previous.get('boundary') or
                any(name not in previous['model'] or not torch.equal(tensor,previous['model'][name])
                    for name,tensor in weights.items())):
            raise ValueError('Initial head must use the same frozen geometry and head type')
        if add_adapter:
            new_weights = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                           if name.startswith(adapter)}
            previous = dict(previous, model=previous['model'] | new_weights)
        if previous.get('source_raster_blend') is not None and args.steps:
            raise ValueError('Source logit blends are frozen evaluation checkpoints')
        load_scene_weights(model,dict(previous,head=args.head))
        if getattr(model.gs_head, 'fixed_pyramid', False) and args.image_size != 504:
            raise ValueError('Use --image-size 504 with a fixed-pyramid checkpoint')
    if args.fixed_gs_pyramid:
        model.gs_head.fixed_pyramid = True
    boundary = None
    if args.boundary:
        boundary_source = torch.load(args.boundary, weights_only=True, map_location='cpu')
        boundary = load_temporal_boundary(boundary_source['model']['temporal'], 'cuda')
    metric_heads = {}
    if args.metric_boundary_comparison:
        state = torch.load(args.metric_boundary_comparison,weights_only=True,map_location='cpu')
        with args.geometry_checkpoint.open('rb') as stream:
            expected_geometry = file_digest(stream,'sha256').hexdigest()
        if state.get('geometry_sha256')!=expected_geometry or set(state['model'])!=set(METRIC_ARMS):
            raise ValueError('Metric boundary checkpoint does not match the frozen DVLT and expected arms')
        metric_heads = {name:load_temporal_boundary(state['model'][name],'cuda') for name in METRIC_ARMS}
    for name, parameter in model.named_parameters():
        trainable = (name.startswith(('gs_head.', 'field_features.', 'geometry_features.'))
                     and not name.startswith('gs_head.source_raster.blend_donor.'))
        if args.color_head_only:
            trainable = name.startswith(('gs_head.color_head.', 'gs_head.color_frequency.', 'gs_head.color_residual.'))
        if args.gaussian_adapter_only:
            trainable = name.startswith(('gs_head.color_head.', 'gs_head.subpixel.', 'gs_head.multiscale_frequency.'))
        if args.feature_readout_only:
            trainable = name.startswith('gs_head.feature_residual.')
        if args.source_raster_only:
            trainable = name.startswith('gs_head.source_raster.')
        if args.leaf_position_only:
            trainable = name.startswith('gs_head.leaf_position.')
        parameter.requires_grad_(trainable or (name == 'log_metric_scale' and args.geometry == 'predicted'
                                                and args.head == 'legacy'))
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if gauge_training:
        if model.depth_gauge is not None or use_field:
            raise ValueError('Depth gauge training requires the original no-F3 scene')
        model.requires_grad_(False)
        model.depth_gauge = DepthGauge(gauge_training).cuda()
        params = dict(model.depth_gauge.named_parameters())
        with args.init_head.open('rb') as stream:
            gauge_base_hash = file_digest(stream, 'sha256').hexdigest()
    if args.exposure_only:
        from gaussian_exposure import GaussianExposure

        if model.gaussian_exposure is not None or model.depth_gauge is not None or use_field or model.qk_adapter:
            raise ValueError('Exposure training requires the original no-F³ scene')
        model.requires_grad_(False)
        model.gaussian_exposure = GaussianExposure().cuda()
        params = dict(model.gaussian_exposure.named_parameters())
    audit_updates = (args.image_size == 504 or args.gaussian_adapter_only or gauge_training or args.feature_readout_only
                     or args.exposure_only or args.source_raster_only or args.rgb_teacher_weight or args.mse_weight)
    perceptual = PerceptualMetrics("cuda") if args.lpips or args.lpips_weight else None
    appearance_teacher = load_rgb(args.assets) if args.rgb_teacher_weight else None
    event_intensity = {}
    if args.event_source_intensity:
        with np.load(args.event_source_intensity, allow_pickle=False) as prepared:
            identities = json.loads(str(prepared['metadata']))['windows']
            images = prepared['intensity']
        event_intensity = {tuple(key): image for key,image in zip(identities,images,strict=True)}
        if len(event_intensity) != len(identities) or images.shape[1:] != (2,480,640):
            raise ValueError('Expected one pair of E2VID source images per registered window')
    if args.steps and not args.init_head and args.validation_only:
        # Hash tensors before scale calibration to audit paired random starts.
        hashes = {name: sha256(param.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()).hexdigest()
                  for name,param in params.items()}
        (args.out/'initial_parameters.json').write_text(json.dumps(hashes, sort_keys=True, indent=2)+'\n')
        audit_updates = True
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    encoder = EventField(args.f3_repository,args.assets/'f3.pth',4) if use_field else None
    detail_encoder = EventField(args.f3_repository,args.assets/'f3.pth',8) if use_field else None
    eval_only = args.steps == 0 and args.init_head is not None
    frozen_validation = eval_only and args.validation_only
    train = [] if eval_only else [(s,i) for s in args.train for i in data[s].indices]
    if args.dsec_span_replace:
        span = [item for item in train if item[0].startswith('DSEC-span/')]
        train = [item for item in train if not item[0].startswith('DSEC-span/')]
        dsec_positions = [i for i, (sequence, _) in enumerate(train)
                          if sequence in dsec_train]
        if not span or len(span) > len(dsec_positions):
            raise ValueError('DSEC span replacement requires enough original DSEC training windows')
        for offset, item in enumerate(span):
            train[dsec_positions[offset * len(dsec_positions) // len(span)]] = item
    val = [] if eval_only and not frozen_validation else [(s,i) for s in args.val for i in data[s].indices]
    if args.mvsec_validation_tail:
        tail = int(len(train) * (1 - args.mvsec_validation_tail))
        start = train[tail][1]
        val, train = train[tail:], [item for item in train[:tail] if item[1] + 4 < start - 18]
    if not eval_only and args.mvsec_calibration:
        grouped = {seq: [frame for name, frame in val if name == seq] for seq in args.val}
        val = [(seq, indices[i]) for seq, indices in grouped.items() if indices
               for i in np.linspace(0,len(indices)-1,min(len(indices),args.val_limit),dtype=int)]
    elif len(val)>args.val_limit:
        val = [val[i] for i in np.linspace(0,len(val)-1,args.val_limit,dtype=int)]
    if (not eval_only and not train) or ((not eval_only or frozen_validation) and not val):
        raise ValueError('Both splits require usable source and target windows')
    mixed = bool(args.eventscape_root)
    fixed_schedule = mixed or bool(args.mvsec_validation_tail)
    train_rng = torch.Generator().manual_seed(args.seed) if fixed_schedule else None
    print('training windows',len(train),'validation windows',len(val),flush=True)
    temporal = bool(args.mvsec_calibration or args.eventscape_cameras or args.dsec_temporal_cameras)

    @lru_cache(maxsize=32)
    def sample(seq,index):
        source = data[seq]
        packets = [source.packet(v,index) for v in (0,1)]
        voxel = torch.stack([voxelize(p) for p in packets]).half()
        field = (torch.stack([encoder(p).half().cpu() for p in packets]) if encoder
                 else torch.zeros((2,32,96,128),dtype=torch.float16))
        detail = (torch.stack([detail_encoder(p).half().cpu() for p in packets]) if detail_encoder
                  else torch.zeros((2,32,240,320),dtype=torch.float16))
        supervision = source.supervision(index) if temporal else stereo_supervision(source,index)
        if args.image_size != 224:
            # Dataset adapters export source K on the original 224x168 grid.
            depth, source_k, *rest = supervision
            source_k = np.stack([resize_intrinsics(k, (224,168), image_size[::-1]) for k in source_k])
            supervision = depth, source_k, *rest
        labels = tuple(torch.as_tensor(x,dtype=torch.float32) for x in supervision)
        return voxel,field,detail,*labels

    def depth_gauge_loss(item):
        voxel, field, _, reference, *_ = sample(*item)
        voxel, field, reference = (tensor[None].cuda().float() for tensor in (voxel, field, reference))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, pos, _ = model.geometry(voxel, field, steps=16, image_size=image_size)
            raw = model.backbone._decode(tokens, *image_size, 1, 2, pos)
        coarse = raw['depth'].reshape(2, 1, *image_size).float()
        depth = F.interpolate(coarse, (480, 640), mode='bilinear', align_corners=False).reshape_as(reference)
        confidence = raw['depth_conf'].reshape(1, 2, *image_size).float()
        depth = depth * model.log_metric_scale.exp()
        cap = 200 if item[0].startswith('Town') else 50
        return model.depth_gauge.loss(voxel, depth, confidence, reference, cap)

    @torch.no_grad()
    def initialize_scale():
        # DVLT scale is ambiguous, but the target camera baseline is in metres.
        # Fit a single scalar on training frames only.
        selected = [train[i] for i in np.linspace(0,len(train)-1,min(12,len(train)),dtype=int)]
        rows = []
        for sequence,index in selected:
            voxel,field,_,depth,*_ = sample(sequence,index)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                tokens,pos,_ = model.geometry(voxel[None].cuda().float(),field[None].cuda().float(),steps=16,image_size=image_size)
                raw = model.backbone._decode(tokens,*image_size,1,2,pos)
            estimate = F.interpolate(raw['depth'][0].float().permute(0,3,1,2),
                                     (480,640),mode='bilinear',align_corners=False)[:,0]
            target = depth.cuda()
            valid = (target>0)&(estimate>0)&torch.isfinite(estimate)
            if not valid.any() and temporal:
                continue
            if not valid.any():
                raise ValueError(f'No valid depth for scale calibration in {sequence}/{index}')
            rows.append(dict(sequence=sequence,frame=index,
                             scale=float((target[valid]/estimate[valid]).median())))
        if not rows:
            raise ValueError('No usable training depths for scale calibration')
        scale = float(np.median([row['scale'] for row in rows]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid training scale')
        model.log_metric_scale.fill_(np.log(scale))
        (args.out/'scale_initialization.json').write_text(json.dumps(
            dict(scale=scale,training_frames=rows),indent=2,allow_nan=False)+'\n')
        print('training-only initial scale',scale,flush=True)

    if args.geometry == 'predicted' and (not args.init_head or args.refit_training_scale):
        initialize_scale()

    @lru_cache(maxsize=32)
    def event_observation(seq,index):
        return tuple(torch.as_tensor(x, dtype=torch.float32) for x in data[seq].event_observation(index))

    @lru_cache(maxsize=32)
    def source_event_observation(seq, index):
        source = data[seq]
        first, last = (index + offset for offset in source.source_offsets)
        if seq.startswith('Town'):
            events, _ = source.sequence.source_interval(first, last)
            shape = (256, 512)
        else:
            events, _ = source.source_interval(first, last)
            shape = (480, 640)
        counts, event_count = signed_event_counts(events, shape)
        counts = counts.astype(np.float32)
        return torch.from_numpy(counts), event_count, sha256(counts.tobytes()).hexdigest()

    @lru_cache(maxsize=32)
    def aligned_source_gray(seq, index):
        depth = sample(seq, index)[3].numpy()
        target, valid = data[seq].event_gray_supervision(index, depth)
        return torch.from_numpy(target), torch.from_numpy(valid)

    @lru_cache(maxsize=4)
    def boundary_counts(seq, index):
        source = data[seq]
        return torch.stack([event_bins(source.packet(view, index), (480,640)) for view in (0,1)])

    def predict(item, empty=False, training=False, source_control=None, zero_appearance=False,
                geometry_check=None, refinement=None, render_controls=None, feature_control=None,
                leaf_allocation=None, source_raster_control=None):
        voxel,field,detail,depth,ki,poses,query,k,gray = (x[None].cuda() for x in sample(*item))
        if empty:
            voxel,field,detail = torch.zeros_like(voxel),torch.zeros_like(field),torch.zeros_like(detail)
        calibrated = (depth,ki,poses) if args.geometry == 'calibrated' else None
        cameras = None
        if (args.reference_sources or source_control in ('both','reference_depth')
                or (training and args.train_reference_gauge)):
            cameras = (ki,poses)
        elif source_control == 'intrinsics' or args.known_source_intrinsics:
            cameras = (ki,None)
        elif source_control == 'poses':
            cameras = (None,poses)
        elif training and args.head != 'legacy':
            cameras = (ki,poses)
        refine = (temporal_corrector(boundary,boundary_counts(*item).cuda(),empty,args.preserve_boundary_scale)
                  if boundary else refinement)
        appearance = (torch.zeros_like(voxel), torch.zeros_like(detail)) if zero_appearance else None
        with torch.autocast('cuda',dtype=torch.bfloat16):
            options = dict(detail_field=detail.float(), steps=16, source_cameras=cameras, image_size=image_size)
            cloud = model(voxel.float(), field.float(), **options, calibrated_geometry=calibrated,
                          training_camera_depth=depth if training and args.train_reference_gauge else None,
                          depth_refinement=refine, appearance_inputs=appearance,
                          return_geometry=(training and args.head in FEEDBACK_HEADS) or feature_control is not None or (
                              args.source_depth_control and source_control == 'both' and not empty),
                          reference_metric_depth=depth if source_control == 'reference_depth' else None,
                          leaf_allocation=leaf_allocation,
                          return_source_raster=source_raster_control is not None
                          or bool(training and args.source_raster_weight),
                          event_leaf_ranking=args.event_leaves, matched_leaf_budget=bool(boundary))
            if feature_control is not None:
                if args.feature_resolution:
                    from nvs_feature_swap import resolution_feature_swap

                    swapped, audit = resolution_feature_swap(
                        model, cloud, voxel.float(), field.float(), options, args.feature_resolution)
                else:
                    swapped, audit = feature_swap(model, feature_donor, cloud, voxel.float(), field.float(), options)
                feature_control.update(cloud=swapped, audit=audit)
        if geometry_check is not None:
            if zero_appearance:
                for key, reference in geometry_check.items():
                    actual = cloud[key]
                    if actual.shape != reference.shape or not torch.allclose(actual, reference, atol=1e-4, rtol=1e-4):
                        raise ValueError(f'Appearance intervention changed {key} in {item}')
            else:
                geometry_check.update({key: cloud[key] for key in ('centers', 'source_depth', 'rotation', 'translation')})
        coverage = None
        if (frozen_validation or model.depth_gauge is not None or (args.report_source_depth and (not training or args.head not in RAY_HEADS))) and not empty:
            cap = 50 if item[0].startswith(('zurich_', 'thun_', 'interlaken_')) else 200
            support = torch.isfinite(depth) & (depth >= .1) & (depth <= cap)
            coverage = {'source_depth_pixels': int(support.sum())}
            if support.any():
                estimate, truth = cloud['source_depth'][support], depth[support]
                if not torch.isfinite(estimate).all() or not (estimate > 0).all():
                    raise ValueError(f'Invalid source depth predictions in {item}')
                coverage.update({f'source_depth_{key}': value for key, value in depth_scores(estimate, truth).items()})
                coverage['source_depth_metric_absrel'] = float(((estimate-truth).abs()/truth).mean())
                if 'render_depth' in cloud:
                    refined = cloud['render_depth'][support]
                    coverage.update({f'render_depth_{key}': value for key,value in depth_scores(refined,truth).items()})
                    coverage['render_depth_metric_absrel'] = float(((refined-truth).abs()/truth).mean())
        if leaf_allocation is not None:
            if coverage is None:
                coverage = {}
            coverage['leaf_exchanges'] = cloud['leaf_exchanges'][0].tolist()
        if training and args.train_reference_gauge:
            camera_gauge = cloud['training_camera_gauge']
            query = query.clone()
            query[..., :3, 3] *= camera_gauge[:, None]
            coverage = dict(coverage or {}, training_camera_gauge=float(camera_gauge[0]))
        if training and args.head in FEEDBACK_HEADS:
            from event_voxel_feedback import feedback_geometry_losses

            losses = feedback_geometry_losses(cloud['raw_geometry'], cloud['feedback_anchor'],
                                              cloud['metric_scale'], depth, ki, poses)
            coverage = dict(coverage or {}, **losses, feedback_coverage=float(cloud['feedback_coverage'][0]))
        render_k = k
        if args.target_pixel_centers:
            # Camera manifests use integer pixel indices. gsplat evaluates at
            # half-integer centers, so move the raster principal point only.
            render_k = k.clone()
            render_k[..., :2, 2] += .5
        if training and args.ray_alpha_weight:
            image,alpha = render(cloud,query,render_k,return_alpha=True)
            alpha_loss = -alpha.float().clamp(1e-5, 1).log().mean()
            coverage = dict(coverage or {}, ray_alpha_loss=alpha_loss)
        elif args.source_camera_control or (args.ray_view_controls and render_controls is not None):
            image,alpha = render(cloud,query,render_k,return_alpha=True)
            coverage = dict(coverage or {}, alpha_mean=float(alpha.mean()),
                            alpha_covered_fraction=float((alpha>=.5).float().mean()))
            if 'fitted_intrinsics' in cloud:
                coverage.update(geometry_audit(cloud,depth,ki,poses,query,k))
        else:
            image = render(cloud,query,render_k)
        if args.source_event_contrast:
            counts, event_count, counts_hash = source_event_observation(*item)
            counts = counts.to(image.device)
            source_pose = torch.eye(4, device=image.device).repeat(2, 1, 1)
            source_pose[1, :3, :3] = cloud['rotation'][0]
            source_pose[1, :3, 3] = cloud['translation'][0]
            source_k = ki[0].float().clone()
            factor = source_k.new_tensor([640 / image_size[1], 480 / image_size[0]])
            source_k[:, :2, :2] *= factor[None, :, None]
            source_k[:, :2, 2] = (source_k[:, :2, 2] + .5) * factor
            with torch.set_grad_enabled(training and args.source_event_contrast == 'normalized'):
                source_images = torch.cat([render(cloud, pose[None], intrinsics[None])
                                           for pose, intrinsics in zip(source_pose, source_k, strict=True)])
                contrast_loss = normalized_contrast_loss(source_images, counts)
            coverage = dict(coverage or {}, source_event_contrast_loss=contrast_loss if training else float(contrast_loss),
                            source_events=event_count, source_event_pixels=int((counts != 0).sum()),
                            source_event_counts_sha256=counts_hash)
        if feature_control is not None:
            feature_control['image'] = render(feature_control.pop('cloud'), query, render_k)
        if render_controls is not None and args.ray_view_controls:
            label, valid = (tensor.cuda() for tensor in aligned_source_gray(*item))
            source_pose = poses[0].clone()
            source_pose[1, :3, :3] = cloud['rotation'][0]
            source_pose[1, :3, 3] = cloud['translation'][0]
            height, width = label.shape[-2:]
            source_k = ki[0].float().clone()
            factor = source_k.new_tensor([width / image_size[1], height / image_size[0]])
            source_k[:, :2, :2] *= factor[None, :, None]
            source_k[:, :2, 2] = (source_k[:, :2, 2] + .5) * factor - .5
            images, support, labeled = ray_view_controls(
                cloud, query, render_k, source_k, source_pose, label, valid)
            render_controls.update(images)
            coverage.update({f'{name}_alpha_covered_fraction': fraction for name, fraction in support.items()})
            coverage['aligned_gray_gaussian_fraction'] = labeled
        elif render_controls is not None:
            render_controls.update(render_attribute_controls(cloud,query,render_k,gray/255))
            if args.render_source_color:
                source_pose,source_k,source_gray = (torch.as_tensor(x,device=image.device,dtype=torch.float32)
                                                   for x in data[item[0]].source_supervision(item[1]))
                painted = source_color_control(cloud,source_pose,source_k,source_gray/255)
                render_controls['source_color'] = render(painted,query,render_k)
            if event_intensity:
                source_gray = torch.as_tensor(event_intensity[item],device=image.device,dtype=torch.float32)
                source_pose = torch.eye(4,device=image.device).repeat(2,1,1)
                source_pose[1,:3,:3] = cloud['rotation'][0]
                source_pose[1,:3,3] = cloud['translation'][0]
                source_k = resize_intrinsics(ki[0,0].cpu().numpy(),image_size[::-1],(640,480))
                source_k[:2,2] += .5
                source_k = torch.as_tensor(source_k,device=image.device,dtype=torch.float32)
                painted = source_color_control(cloud,source_pose,source_k,source_gray)
                render_controls['event_color'] = render(painted,query,render_k)
                blended = {**cloud, 'gray': cloud['gray'].lerp(painted['gray'],.5)}
                render_controls['event_color_blend'] = render(blended,query,render_k)
                if args.event_detail_control:
                    centers = cloud['centers'][0]
                    appearance = cloud['gray'][0,:,0].float()
                    colors, visible = sample_source_color(centers,source_pose,source_k,source_gray)
                    matched = restore_source_contrast(colors,appearance,visible)
                    smooth = F.avg_pool2d(source_gray[:,None],31,stride=1,padding=15,count_include_pad=False)[:,0]
                    detail, visible = sample_source_color(centers,source_pose,source_k,source_gray-smooth)
                    sharpened = (appearance+.5*detail*visible).clamp(0,1)
                    for label, color in (('event_color_matched',matched),('event_high_frequency',sharpened)):
                        render_controls[label] = render({**cloud,'gray':color[None,:,None]},query,render_k)
        count = cloud.get('gaussian_count')
        if (args.eventscape_cameras or args.dsec_temporal_cameras) and count is None:
            count = (cloud['centers'].shape[1],)
        event_loss = None
        if args.event_weight and training:
            previous,grid,counts = (x.cuda() for x in event_observation(*item))
            if len(counts):
                earlier = render(cloud,previous[None],k)
                images = torch.stack((earlier,image),dim=1)
                values = F.grid_sample(images,grid[None,None],align_corners=False)[0,:,0]
                before,after = (values+1/255).log()
                event_loss = F.smooth_l1_loss(after-before,args.event_threshold*counts,
                                              beta=args.event_threshold)
        source_loss = teacher_loss = None
        if source_raster_control is not None:
            label, valid = (tensor.cuda() for tensor in aligned_source_gray(*item))
            source_prediction = cloud['source_raster_color'][0]
            source_raster_control['metrics'] = masked_source_raster_metrics(source_prediction, label, valid)
            if source_raster_control['preview']:
                source_raster_control['panes'] = (label, valid, source_prediction)
        if training and args.source_raster_weight:
            label, valid = (tensor.cuda() for tensor in aligned_source_gray(*item))
            residual = cloud['source_raster_color'][0] - label
            horizontal = valid[..., 1:] & valid[..., :-1]
            vertical = valid[..., 1:, :] & valid[..., :-1, :]
            color_loss = residual.masked_select(valid).abs().sum() / valid.sum().clamp_min(1)
            x_loss = residual.diff(dim=-1).masked_select(horizontal).abs().sum() / horizontal.sum().clamp_min(1)
            y_loss = residual.diff(dim=-2).masked_select(vertical).abs().sum() / vertical.sum().clamp_min(1)
            source_loss = color_loss + .25 * (x_loss + y_loss)
            coverage = dict(coverage or {}, aligned_source_pixels=int(valid.sum()))
            if args.front_color_weight:
                grid = cloud['front_source_grid'].float()
                front_label = F.grid_sample(label[:, None].float(), grid, align_corners=False)[:, 0]
                supported = F.grid_sample(valid[:, None].float(), grid, align_corners=False)[:, 0] > .999
                front_gray = cloud['gray'][0, :front_label.numel(), 0].reshape_as(front_label)
                front_loss = ((front_gray-front_label).abs()*supported).sum() / supported.sum().clamp_min(1)
                coverage.update(front_color_loss=front_loss, front_color_samples=int(supported.sum()))
        if training and (args.source_view_weight or args.leaf_color_weight):
            queries,source_k,labels = (torch.as_tensor(x,device=image.device,dtype=torch.float32)
                                       for x in data[item[0]].source_supervision(item[1]))
            labels = labels/255
            if args.leaf_color_weight:
                source_k = source_k.clone()
                source_k[:2,2] += .5
                with torch.no_grad():
                    source_color, visible = sample_source_color(cloud['centers'][0],queries,source_k,labels)
                if visible.any():
                    source_loss = F.l1_loss(cloud['gray'][0,visible,0].float(), source_color[visible])
            else:
                source_images = torch.cat([render(cloud,pose[None],source_k[None]) for pose in queries])
                source_l1 = (source_images-labels).abs().mean()
                _,source_ssim = gray_metrics(source_images,labels)
                source_loss = (1-args.ssim_weight)*source_l1 + args.ssim_weight*(1-source_ssim.mean())
                if appearance_teacher is not None:
                    rgb = torch.as_tensor(data[item[0]].source_rgb(item[1]), device=image.device)
                    teacher_width = args.rgb_teacher_image_size
                    teacher_loss = rgb_appearance_loss(appearance_teacher, source_images, rgb,
                                                       (teacher_width * 3 // 4, teacher_width))
        return image,gray/255,count,event_loss,coverage,source_loss,teacher_loss

    @lru_cache(maxsize=32)
    def overlap(seq,index):
        # Nominal angular overlap from calibration, independent of model output.
        _,_,_,_,ki,poses,query,k,_ = sample(seq,index)
        y,x = np.indices((480,640))
        pixels = np.stack([x,y,np.ones_like(x)],-1)
        rays = pixels @ np.linalg.inv(k.numpy()).T
        mask = np.zeros((480,640),dtype=bool)
        for source_k,pose in zip(ki,poses):
            transform = np.linalg.solve(pose.numpy(),query.numpy())
            projected = rays @ transform[:3,:3].T @ resize_intrinsics(
                source_k.numpy(),image_size[::-1],(640,480)).T
            z = projected[...,2]
            mask |= ((z>0)&(projected[...,0]>=0)&(projected[...,0]<640*z)&
                     (projected[...,1]>=0)&(projected[...,1]<480*z))
        if not mask.any():
            raise ValueError(f'No nominal camera overlap for {seq}')
        return torch.from_numpy(mask).cuda()

    @torch.no_grad()
    def evaluate(windows, label, native=False):
        rows = []
        previewed = set()
        report_raster = args.report_source_raster or (args.source_raster_weight and not args.source_raster_only)
        raster_dir = None
        if args.save_query_rasters and (not args.steps or label == f'{args.steps:06}'):
            raster_dir = args.out / f'rasters_{label}'
            raster_dir.mkdir()
        for index,item in enumerate(windows):
            row = dict(sequence=item[0], frame=item[1])
            domain = 'eventscape' if item[0].startswith('Town') else 'dsec'
            identified = (feature_donor is not None or model.depth_gauge is not None or args.report_source_depth
                          or (mixed and args.image_size == 504 and args.mse_weight))
            domain_preview = identified and domain not in previewed
            if identified:
                sequence = data[item[0]]
                row.update(sources=[item[1] + offset for offset in sequence.source_offsets],
                           target=item[1] + sequence.target_offset)
            preview = []
            source_previews = {}
            metric_rasters = {}
            mask = overlap(*item)
            row["overlap_fraction"] = float(mask.float().mean())
            native_gray = None
            if native:
                sequence = data[item[0]]
                native_gray = torch.as_tensor(sequence.native_gray(item[1]), device=mask.device)[None]/255
                source = cv2.cvtColor(sequence.sequence.rgb(item[1]), cv2.COLOR_RGB2GRAY)
                source = torch.as_tensor(source, device=mask.device)[None]/255
                psnr,ssim = gray_metrics(source,native_gray)
                row.update(source_copy_psnr=float(psnr[0]),source_copy_ssim=float(ssim[0]))
            if label.startswith('test') and args.dsec_temporal_cameras and not native:
                source = torch.as_tensor(data[item[0]].gray(item[1]),device=mask.device)[None]/255
                target = sample(*item)[-1][None].to(mask.device)/255
                psnr,ssim = gray_metrics(source,target)
                row.update(source_copy_psnr=float(psnr[0]),source_copy_ssim=float(ssim[0]))
            variants = [('matched',False,None),('zero',True,None)]
            allocation_modes = {}
            if args.leaf_allocation_study:
                for mode in ALLOCATION_MODES:
                    for condition, empty in (('matched', False), ('zero', True)):
                        key = f'{condition}_{mode}'
                        variants.append((key, empty, None))
                        allocation_modes[key] = mode
            geometry_check = None
            if args.appearance_control:
                variants.append(('zero_appearance',False,None))
                geometry_check = {}
            if args.source_camera_control:
                variants += [('matched_calibrated',False,'both'),('zero_calibrated',True,'both')]
            if args.source_camera_components:
                variants += [('matched_intrinsics',False,'intrinsics'),('matched_poses',False,'poses')]
            if args.source_depth_control:
                variants.append(('matched_reference_depth',False,'reference_depth'))
            refinements = {}
            if metric_heads:
                refinements = metric_boundary_refinements(metric_heads,boundary_counts(*item).cuda(),
                                                          model.log_metric_scale.exp())
                variants += [(key,False,None) for key in refinements]
            for key,empty,source_control in variants:
                render_controls = {} if (args.render_attribute_controls or args.ray_view_controls) and key == 'matched' else None
                feature_control = {} if feature_donor is not None or args.feature_resolution else None
                raster_control = (dict(preview=domain_preview) if report_raster and
                                  key in ('matched', 'zero') else None)
                image,gray,count,_,coverage,_,_ = predict(
                    item,empty,source_control=source_control,zero_appearance=key == 'zero_appearance',
                    geometry_check=geometry_check if key in ('matched','zero_appearance') else None,
                    refinement=refinements.get(key),render_controls=render_controls,feature_control=feature_control,
                    leaf_allocation=allocation_modes.get(key), source_raster_control=raster_control)
                if raster_control is not None:
                    row[f'{key}_source_raster'] = raster_control['metrics']
                    if domain_preview:
                        source_previews[key] = raster_control['panes']
                if coverage is not None:
                    row.update({f'{key}_{metric}':value for metric,value in coverage.items()})
                if count is not None:
                    row[key+'_gaussian_count'] = int(count[0])
                mse_overlap = (image-gray)[:,mask].square().mean()
                row[key+'_overlap_psnr'] = float(-10*mse_overlap.clamp_min(1e-12).log10())
                if native:
                    image = F.interpolate(image[:,None], size=(256,512), mode='area')[:,0]
                    gray = native_gray
                if raster_dir is not None and key in ('matched', 'zero'):
                    metric_rasters.update(target=gray, **{key: image})
                psnr,ssim = gray_metrics(image,gray)
                row[key+'_psnr'],row[key+'_ssim'] = float(psnr[0]),float(ssim[0])
                if args.photometric_oracle and key in ('matched', 'zero'):
                    row[f'{key}_photometric_oracle'] = {
                        metric: float(value[0]) for metric, value in gray_photometric_oracle(image, gray).items()
                    }
                row[key+"_ssim_evggs"] = float(gray_metrics(image,gray,padded=True)[1][0])
                if args.lpips:
                    row.update({f"{key}_{metric}":value for metric,value in perceptual(image,gray).items()})
                if render_controls:
                    scores = {}
                    control_preview = [gray[0], image[0]]
                    for name, estimate in render_controls.items():
                        if native:
                            estimate = F.interpolate(estimate[:, None], size=gray.shape[-2:], mode='area')[:, 0]
                        ctrl_psnr, ctrl_ssim = gray_metrics(estimate,gray)
                        scores[name] = {'psnr': float(ctrl_psnr[0]), 'ssim': float(ctrl_ssim[0])}
                        if args.lpips:
                            scores[name].update(perceptual(estimate,gray))
                        if raster_dir is not None and args.ray_view_controls:
                            metric_rasters[name] = estimate
                        control_preview.append(estimate[0])
                    row['render_attribute_controls'] = scores
                    if index == 0 or (args.ray_view_controls and domain_preview):
                        panel = torch.cat(control_preview,dim=1).clamp(0,1).mul(255).round().byte().cpu().numpy()
                        suffix = f'{label}_{domain}' if args.ray_view_controls else label
                        if not cv2.imwrite(str(args.out/f'attribute_controls_{suffix}.png'),panel):
                            raise OSError('Could not save rendering control preview')
                if index == 0 or domain_preview:
                    if not preview:
                        preview.append(gray[0])
                    preview.append(image[0])
                if feature_control is not None:
                    swapped = feature_control['image']
                    if native:
                        swapped = F.interpolate(swapped[:, None], size=(256, 512), mode='area')[:, 0]
                    psnr, ssim = gray_metrics(swapped, gray)
                    row[f'{key}_features'] = dict(psnr=float(psnr[0]), ssim=float(ssim[0]),
                                                  **perceptual(swapped, gray), **feature_control['audit'])
                    if domain_preview:
                        preview.append(swapped[0])
            if source_previews:
                target, valid, real = source_previews['matched']
                zero = source_previews['zero'][2]
                panel = torch.cat([torch.cat(views, dim=1) for views in zip(
                    target.masked_fill(~valid, 0), valid.float(), real, zero, strict=True)])
                img = panel.clamp(0, 1).mul(255).round().byte().cpu().numpy()
                if not cv2.imwrite(str(args.out / f'source_raster_{label}_{domain}.png'), img):
                    raise OSError('Could not save source raster preview')
            if preview:
                comparison = torch.cat(preview,dim=1).clamp(0,1).mul(255).round().byte().cpu().numpy()
                suffix = f'{label}_{domain}' if domain_preview else label
                if not cv2.imwrite(str(args.out/f'preview_{suffix}.png'),comparison):
                    raise OSError('Could not save the validation preview')
                previewed.add(domain)
            if raster_dir is not None:
                row['query_rasters'] = write_query_rasters(
                    raster_dir, f'{item[0].replace("/", "_")}__{item[1]:06d}', metric_rasters)
            rows.append(row)
        (args.out/f'val_{label}.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        print('evaluation',label,{k:sum(r[k] for r in rows)/len(rows)
                                  for k in ('matched_psnr','zero_psnr','matched_ssim','zero_ssim')},flush=True)

    if not eval_only or frozen_validation:
        evaluate(val,'000000')
    training_started = perf_counter()
    for step in range(1,args.steps+1):
        projected_grads = None
        if fixed_schedule:
            position = (step-1) % len(train)
            if position == 0:
                order = torch.randperm(len(train),generator=train_rng).tolist()
            item = train[order[position]]
        else:
            item = train[int(torch.randint(len(train),(1,)))]
        if gauge_training:
            loss, supervised_pixels = depth_gauge_loss(item)
            gauge_depth_loss = loss
            gauge_render_loss = None
            if args.depth_gauge_render_weight:
                image, gray, *_ = predict(item, training=True)
                _, similarity = gray_metrics(image, gray)
                gauge_render_loss = ((1 - args.ssim_weight) * (image - gray).abs().mean()
                                     + args.ssim_weight * (1 - similarity.mean()))
                project = args.depth_gauge_project_render_gradients
                if step in (1, 2) or project:
                    parameters = tuple(params.values())
                    render_grads = torch.autograd.grad(gauge_render_loss, parameters, retain_graph=not project)
                    depth_grads = torch.autograd.grad(gauge_depth_loss, parameters, retain_graph=not project)
                    render_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in render_grads]))
                    depth_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in depth_grads]))
                    dot = sum((a * b).sum() for a, b in zip(render_grads, depth_grads, strict=True))
                    if step in (1, 2):
                        render_grad_norm = float(render_norm)
                        depth_grad_norm = float(depth_norm)
                        gradient_cosine = float(dot / (render_norm * depth_norm).clamp_min(1e-12))
                    if project:
                        conflict = (dot / depth_norm.square().clamp_min(1e-12)).clamp(max=0.)
                        corrected_render_grads = [r - conflict * d
                                                  for r, d in zip(render_grads, depth_grads, strict=True)]
                        projected_grads = [d + args.depth_gauge_render_weight * r
                                           for d, r in zip(depth_grads, corrected_render_grads, strict=True)]
                        if step in (1, 2):
                            corrected_dot = sum((r * d).sum() for r, d in zip(corrected_render_grads, depth_grads,
                                                                            strict=True))
                            corrected_cosine = float(corrected_dot / (render_norm * depth_norm).clamp_min(1e-12))
                loss = loss + args.depth_gauge_render_weight * gauge_render_loss
            l1 = ssim = event_loss = source_loss = teacher_loss = None
            perceptual_loss = squared_error = gradient_error = None
        else:
            image,gray,_,event_loss,train_coverage,source_loss,teacher_loss = predict(item,training=True)
            l1 = (image-gray).abs().mean()
            _,ssim = gray_metrics(image,gray)
            loss = (1-args.ssim_weight)*l1 + args.ssim_weight*(1-ssim.mean())
            if args.head in FEEDBACK_HEADS:
                loss = loss + .2 * train_coverage['feedback_depth_loss'] + .1 * (
                    train_coverage['feedback_ray_loss'] + train_coverage['feedback_origin_loss'])
            squared_error = gradient_error = None
            if args.ray_alpha_weight:
                loss = loss + args.ray_alpha_weight * train_coverage['ray_alpha_loss']
            if args.mse_weight:
                squared_error = (image-gray).float().square().mean()
                loss = loss + args.mse_weight*squared_error
            if args.gradient_weight:
                gradient_error = gradient_pyramid_loss(image,gray)
                loss = loss + args.gradient_weight*gradient_error
            if event_loss is not None:
                loss = loss + args.event_weight*event_loss
            if args.source_event_contrast == 'normalized':
                loss = loss + .05 * train_coverage['source_event_contrast_loss']
            if source_loss is not None:
                loss = loss + (args.source_view_weight + args.leaf_color_weight + args.source_raster_weight)*source_loss
            if args.front_color_weight:
                loss = loss + args.front_color_weight * train_coverage['front_color_loss']
            if teacher_loss is not None:
                loss = loss + args.rgb_teacher_weight*teacher_loss
            perceptual_loss = None
            if args.lpips_weight:
                reduced = F.interpolate(torch.stack((image,gray),dim=1),size=(192,256),mode='area')
                perceptual_loss = perceptual.vgg_loss(*reduced.unbind(1))
                loss = loss + args.lpips_weight*perceptual_loss
        optimizer.zero_grad(set_to_none=True)
        if projected_grads is None:
            loss.backward()
        else:
            for parameter, gradient in zip(params.values(), projected_grads, strict=True):
                parameter.grad = gradient
        norm = torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        if not gauge_training or supervised_pixels or args.depth_gauge_render_weight:
            optimizer.step()
        if fixed_schedule:
            with (args.out/'train.jsonl').open('a') as stream:
                row = dict(step=step, sequence=item[0], frame=item[1],
                           loss=float(loss.detach()), grad_norm=float(norm))
                if args.front_color_weight:
                    row.update(front_color_loss=float(train_coverage['front_color_loss'].detach()),
                               front_color_samples=train_coverage['front_color_samples'])
                if args.ray_alpha_weight:
                    row['ray_alpha_loss'] = float(train_coverage['ray_alpha_loss'].detach())
                if args.dsec_span_training and item[0].startswith('DSEC-span/'):
                    row['sources'], row['target'] = data[item[0]].sample_frames(item[1])
                if args.train_reference_gauge:
                    row['training_camera_gauge'] = train_coverage['training_camera_gauge']
                if args.source_event_contrast:
                    row.update(source_event_contrast_loss=float(train_coverage['source_event_contrast_loss'].detach()),
                               source_events=train_coverage['source_events'],
                               source_event_pixels=train_coverage['source_event_pixels'],
                               source_event_counts_sha256=train_coverage['source_event_counts_sha256'])
                if args.head in FEEDBACK_HEADS:
                    row.update({key: float(train_coverage[key].detach()) for key in
                                ('feedback_depth_loss', 'feedback_ray_loss', 'feedback_origin_loss')},
                               feedback_coverage=train_coverage['feedback_coverage'])
                if gauge_training:
                    row['depth_pixels'] = supervised_pixels
                    if gauge_render_loss is not None:
                        row['depth_loss'] = float(gauge_depth_loss.detach())
                        row['render_loss'] = float(gauge_render_loss.detach())
                        if project:
                            row['render_conflicted'] = bool(dot < 0)
                        if step in (1, 2):
                            row['render_grad_norm'] = render_grad_norm
                            row['depth_grad_norm'] = depth_grad_norm
                            row['render_depth_gradient_cosine'] = gradient_cosine
                            if project:
                                row['projected_render_component_along_depth'] = corrected_cosine
                if audit_updates:
                    row['elapsed_seconds'] = round(perf_counter() - training_started, 3)
                if audit_updates and step in (1, 2, args.steps):
                    row['parameter_grad_norms'] = {
                        name: float(parameter.grad.norm()) for name, parameter in params.items()
                        if parameter.grad is not None
                    }
                if perceptual_loss is not None:
                    row['lpips_loss'] = float(perceptual_loss.detach())
                if source_loss is not None:
                    key = ('source_raster_loss' if args.source_raster_weight else
                           'source_leaf_color_loss' if args.leaf_color_weight else 'source_view_loss')
                    row[key] = float(source_loss.detach())
                    if args.source_raster_weight:
                        row['aligned_source_pixels'] = train_coverage['aligned_source_pixels']
                if teacher_loss is not None:
                    row['rgb_teacher_loss'] = float(teacher_loss.detach())
                if squared_error is not None:
                    row['mse_loss'] = float(squared_error.detach())
                if gradient_error is not None:
                    row['gradient_loss'] = float(gradient_error.detach())
                stream.write(json.dumps(row,allow_nan=False)+'\n')
        if gauge_training and (step == 1 or step % 20 == 0):
            entries = ['step', step, 'depth_loss', float(gauge_depth_loss.detach()),
                       'pixels', supervised_pixels, 'grad', float(norm)]
            if gauge_render_loss is not None:
                entries.extend(('render_loss', float(gauge_render_loss.detach())))
            print(*entries, flush=True)
        elif step==1 or step%20==0:
            print('step',step,'loss',float(loss.detach()),'l1',float(l1.detach()),
                  'ssim',float(ssim.detach().mean()),'grad',float(norm),
                  'event',float(event_loss.detach()) if event_loss is not None else None,flush=True)
        if step==args.steps or step%100==0:
            tmp = args.out/'latest.pt.tmp'
            starting_weights = previous['model'] if (
                args.color_head_only or args.leaf_position_only or args.gaussian_adapter_only or gauge_training
                or args.feature_readout_only or args.exposure_only or args.source_raster_only) else weights
            trained_weights = {name: parameter.detach().cpu() for name, parameter in params.items()}
            state = dict(starting_weights) if gauge_training or args.exposure_only else starting_weights | trained_weights
            if args.head != 'legacy':
                state['log_metric_scale'] = model.log_metric_scale.detach().cpu()
            payload = dict(model=state, step=step, geometry=args.geometry, f3=use_field, head=args.head)
            if args.image_size != 224:
                payload['image_size'] = args.image_size
            if getattr(model.gs_head, 'fixed_pyramid', False):
                payload['fixed_gs_pyramid'] = True
            if gauge_training:
                payload['depth_gauge'] = dict(arm=gauge_training, base_sha256=gauge_base_hash,
                                              model=trained_weights)
            if args.exposure_only:
                payload['gaussian_exposure'] = trained_weights
            if boundary:
                payload.update(boundary={key: p.detach().cpu() for key,p in boundary.state_dict().items()},
                               event_leaves=args.event_leaves,
                               preserve_boundary_scale=args.preserve_boundary_scale)
            torch.save(payload,tmp)
            tmp.replace(args.out/'latest.pt')
            if args.save_every and step % args.save_every == 0:
                archive = args.out/f'step_{step:06}.pt.tmp'
                torch.save(payload,archive)
                archive.replace(args.out/f'step_{step:06}.pt')
            if step == args.steps:
                archive = args.out/f'step_{step:06}.pt.tmp'
                torch.save(payload,archive)
                archive.replace(args.out/f'step_{step:06}.pt')
        if mixed and step % len(train) == 0 and step < args.steps:
            evaluate(val,f'{step:06}')
    if args.steps:
        evaluate(val,f'{args.steps:06}')
    if not args.validation_only:
        chosen = {(sequence, int(index)) for sequence, index in args.test_window or ()}
        if chosen:
            available = {(name, index) for names, _ in test.values() for name in names for index in data[name].indices}
            if missing := chosen - available:
                raise ValueError(f'Unknown held-out windows: {sorted(missing)}')
        for label, (names, native) in test.items():
            windows = [(name,index) for name in names for index in data[name].indices]
            if chosen:
                windows = [item for item in windows if item in chosen]
                if not windows:
                    continue
            if args.render_attribute_controls and args.test_limit and len(windows) > args.test_limit:
                positions = np.linspace(0,len(windows)-1,args.test_limit,dtype=int)
                windows = [windows[i] for i in positions]
            evaluate(windows[:args.test_limit],label,native)


def main(args):
    frozen_validation = args.validation_only and args.steps == 0
    research_ray = args.head in FEEDBACK_HEADS or (
        args.head in GRAY_HEADS and (args.dsec_span_queries or args.source_event_contrast))
    if not np.isfinite(args.ray_alpha_weight) or args.ray_alpha_weight < 0 or (
            args.ray_alpha_weight and not (args.head in ('ray_joint', DETAIL_HEAD, *FEEDBACK_HEADS)
                                           and args.validation_only and args.steps)):
        raise ValueError('Coverage supervision requires joint ray training')
    spatial_query = args.head == 'ray_joint_feedback_spatial' and args.dsec_span_queries and not args.train_reference_gauge
    if args.save_query_rasters and (not args.init_head or (args.steps and not (args.source_event_contrast or spatial_query))):
        raise ValueError('Query raster export requires a frozen evaluation or a supported terminal validation')
    if args.fixed_gs_pyramid and (args.image_size != 504 or args.head != 'octree_pixel_visibility_only'):
        raise ValueError('Fixed Gaussian pyramid requires the 504 visibility head')
    if args.report_source_raster and not (
            frozen_validation and args.report_source_depth and args.init_head and args.target_offset == 4
            and (args.known_source_intrinsics or args.reference_sources)
            and args.head in ('octree_pixel_visibility_only', SOURCE_RASTER_HEAD, EVENT_APPEARANCE_HEAD, *GRAY_HEADS)):
        raise ValueError('Source raster diagnostics require frozen mixed validation with known intrinsics')
    if args.source_raster_only and (
            not args.init_head or not args.steps or not args.validation_only or not args.known_source_intrinsics
            or not args.dsec_temporal_cameras or not args.eventscape_cameras or args.target_offset != 4
            or args.head != SOURCE_RASTER_HEAD or args.depth_gauge_training or args.gaussian_adapter_only
            or args.color_head_only or args.leaf_position_only or args.feature_readout_only or args.exposure_only
            or args.boundary or args.dsec_span_training
            or any((args.event_weight, args.source_view_weight, args.leaf_color_weight, args.lpips_weight,
                    args.mse_weight, args.gradient_weight, args.rgb_teacher_weight))):
        raise ValueError('Source-raster training requires the frozen mixed temporal visibility head')
    joint_source_supervision = (
        ((args.head in ('octree_pixel_visibility_only', EVENT_APPEARANCE_HEAD) and args.init_head)
         or (args.head in GRAY_HEADS and not args.init_head) or (research_ray and args.init_head))
        and args.steps and args.validation_only and args.geometry == 'predicted'
        and args.known_source_intrinsics and args.target_offset == 4
        and args.dsec_temporal_cameras and args.eventscape_cameras
        and not any((args.source_view_weight, args.leaf_color_weight, args.depth_gauge_training, args.boundary,
                     args.color_head_only, args.gaussian_adapter_only, args.leaf_position_only,
                     args.feature_readout_only, args.exposure_only,
                     args.dsec_span_training and not research_ray)))
    if (not np.isfinite(args.source_raster_weight) or args.source_raster_weight < 0
            or args.source_raster_weight and not (args.source_raster_only or joint_source_supervision)):
        raise ValueError('Aligned source supervision requires a source-raster adapter or matched mixed head training')
    if args.source_event_contrast and (
            not joint_source_supervision or not args.source_raster_weight or args.head != 'ray_joint'
            or args.image_size != 504 or not args.init_head or args.dsec_span_training or args.train_reference_gauge):
        raise ValueError('Source event contrast requires matched 504 joint training with predicted source poses')
    if args.photometric_oracle and not (frozen_validation and args.report_source_depth and args.init_head):
        raise ValueError('The target-fitted photometric diagnostic requires frozen fixed-window validation')
    if args.feature_swap and not (
            args.init_head and args.steps == 0 and args.known_source_intrinsics and args.lpips
            and args.dsec_temporal_cameras and args.eventscape_cameras and args.target_offset == 4
            and args.head == 'octree_pixel_visibility_only'
            and not any((args.appearance_control, args.metric_boundary_comparison, args.render_attribute_controls))):
        raise ValueError('Feature swap requires the fixed mixed temporal evaluation with LPIPS and original frozen head')
    if args.feature_resolution and not (
            frozen_validation and args.init_head and args.known_source_intrinsics and args.lpips
            and args.dsec_temporal_cameras and args.eventscape_cameras and args.target_offset == 4
            and args.head == PIXEL_ATTRIBUTES_HEAD and args.feature_resolution != args.image_size
            and not any((args.feature_swap, args.appearance_control, args.metric_boundary_comparison,
                         args.render_attribute_controls, args.source_depth_control, args.leaf_allocation_study))):
        raise ValueError('Cross-resolution features require frozen pixel-first validation with fixed cameras')
    if frozen_validation and not (args.init_head and (args.dsec_temporal_cameras or args.eventscape_cameras)
                                  and (args.known_source_intrinsics or args.reference_sources)):
        raise ValueError('Frozen validation requires a trained head, temporal cameras and known source intrinsics')
    if args.test_window and (args.steps or not args.init_head or args.validation_only or args.test_limit
                             or not (args.dsec_temporal_cameras or args.eventscape_cameras)):
        raise ValueError('Explicit test windows require frozen temporal evaluation without a window limit')
    if args.mvsec_validation_tail and (
            not args.mvsec_calibration or not args.color_head_only or not args.validation_only
            or len(args.train or ()) != 1 or args.val
            or not 0 < args.mvsec_validation_tail < .5):
        raise ValueError('MVSEC tail validation requires one training flight and no explicit validation flight')
    if args.appearance_control and (args.steps or args.head not in ('octree_pixel', *VISIBILITY_HEADS)):
        raise ValueError('Appearance control requires evaluation of a frozen pixel-color octree head')
    if not np.isfinite(args.source_view_weight) or args.source_view_weight < 0:
        raise ValueError('Source-view weight must be finite and nonnegative')
    if not np.isfinite(args.leaf_color_weight) or args.leaf_color_weight < 0:
        raise ValueError('Leaf color weight must be finite and nonnegative')
    if args.color_head_only and (not args.init_head or not args.steps or args.head not in VISIBILITY_HEADS):
        raise ValueError('Color-only training requires an initialized visibility head')
    if args.leaf_position_only and (args.color_head_only or not args.init_head or not args.steps
                                    or args.head != LEAF_POSITION_HEAD):
        raise ValueError('Leaf-position training requires the initialized leaf-position head')
    if args.gaussian_adapter_only and (
            not args.init_head or not args.steps or args.color_head_only or args.leaf_position_only
            or args.head not in ('octree_pixel_visibility_only', SUBPIXEL_HEAD, SURFACE_SUBPIXEL_HEAD,
                                 MULTISCALE_FREQUENCY_HEAD)):
        raise ValueError('Gaussian adapter training requires an initialized matched control or adapter head')
    if args.depth_gauge_training and (
            not args.init_head or not args.steps or not args.validation_only or not args.known_source_intrinsics
            or not args.dsec_temporal_cameras or not args.eventscape_root or args.target_offset != 4
            or args.head != 'octree_pixel_visibility_only' or args.gaussian_adapter_only
            or args.color_head_only or args.leaf_position_only or args.boundary
            or any((args.source_view_weight, args.leaf_color_weight, args.event_weight, args.lpips_weight,
                    args.mse_weight, args.gradient_weight))):
        raise ValueError('Depth gauge training requires the frozen mixed temporal visibility head')
    if (not np.isfinite(args.depth_gauge_render_weight) or args.depth_gauge_render_weight < 0
            or args.depth_gauge_render_weight and args.depth_gauge_training is None):
        raise ValueError('A nonnegative depth-gauge rendering weight requires a depth-gauge arm')
    if args.depth_gauge_project_render_gradients and (
            not args.depth_gauge_render_weight or args.depth_gauge_training != 'shape'):
        raise ValueError('Projected rendering gradients require the relative-depth rendering arm')
    if args.feature_readout_only and (
            not args.init_head or not args.steps or not args.validation_only or not args.known_source_intrinsics
            or not args.dsec_temporal_cameras or not args.eventscape_root or args.target_offset != 4
            or args.head != FEATURE_READOUT_HEAD or args.gaussian_adapter_only or args.color_head_only
            or args.leaf_position_only or args.boundary):
        raise ValueError('Feature-only training requires the initialized mixed temporal feature readout')
    if args.exposure_only and (
            not args.init_head or not args.steps or not args.validation_only or not args.known_source_intrinsics
            or not args.dsec_temporal_cameras or not args.eventscape_root or args.target_offset != 4
            or args.head != 'octree_pixel_visibility_only' or args.depth_gauge_training or args.gaussian_adapter_only
            or args.color_head_only or args.leaf_position_only or args.feature_readout_only or args.boundary
            or any((args.event_weight, args.source_view_weight, args.leaf_color_weight, args.lpips_weight,
                    args.mse_weight, args.gradient_weight))):
        raise ValueError('Exposure training requires the frozen mixed temporal visibility head')
    span_head_training = (
        args.head == PIXEL_ATTRIBUTES_HEAD and args.init_head and args.steps and args.validation_only
        and args.geometry == 'predicted' and args.known_source_intrinsics and args.target_offset == 4
        and args.dsec_temporal_cameras and args.eventscape_cameras
        and not any((args.boundary, args.depth_gauge_training, args.exposure_only, args.feature_readout_only,
                     args.gaussian_adapter_only, args.color_head_only, args.leaf_position_only,
                     args.source_raster_only, args.source_raster_weight, args.source_view_weight,
                     args.event_weight, args.rgb_teacher_weight)))
    if args.head in FEEDBACK_HEADS and (args.image_size != 504 or not args.init_head or not args.known_source_intrinsics
                                      or not args.dsec_temporal_cameras or not args.eventscape_cameras):
        raise ValueError('Coarse feedback training and short-window scoring use the 504 mixed temporal protocol')
    ray_query_training = (args.head in GRAY_HEADS and (args.head not in FEEDBACK_HEADS or spatial_query)
                          and args.image_size == 504 and args.init_head and args.steps
                          and args.validation_only and args.geometry == 'predicted' and args.known_source_intrinsics
                          and args.target_offset == 4 and args.dsec_temporal_cameras and args.eventscape_cameras
                          and args.dsec_span_sources == 'varying' and args.dsec_span_replace and args.dsec_span_queries
                          and not any((args.source_view_weight, args.event_weight, args.boundary,
                                       args.depth_gauge_training, args.leaf_color_weight)))
    if (args.dsec_span_queries or args.train_reference_gauge) and not (ray_query_training and args.dsec_span_training):
        raise ValueError('Paired ray queries and reference gauge require mixed 504 gray-ray head training')
    span_head_training = span_head_training or ray_query_training
    if bool(args.dsec_span_training) != bool(args.dsec_span_sources) or (
            args.dsec_span_training and not (args.feature_readout_only or args.exposure_only
                                             or args.depth_gauge_training == 'scale' or span_head_training)):
        raise ValueError('DSEC span supervision requires frozen geometry training and an explicit source policy')
    if args.dsec_span_replace and not (args.dsec_span_training and span_head_training):
        raise ValueError('DSEC span replacement requires mixed training with an eligible Gaussian head')
    if args.report_source_depth and not (args.dsec_temporal_cameras and args.eventscape_root and
            (args.init_head or (args.head in RAY_HEADS and args.validation_only and args.known_source_intrinsics))):
        raise ValueError('Source depth reporting requires a mixed temporal checkpoint or ray-head validation')
    if args.leaf_allocation_study and (
            not args.init_head or args.steps or not args.known_source_intrinsics or args.head not in VISIBILITY_HEADS
            or args.feature_swap or args.metric_boundary_comparison or not args.report_source_depth):
        raise ValueError('Leaf allocation study requires a frozen temporal visibility head and depth reporting')
    if args.leaf_color_weight and (not args.color_head_only or args.source_view_weight
                                    or not (args.dsec_temporal_cameras or args.eventscape_cameras
                                            or args.mvsec_calibration)):
        raise ValueError('Leaf color supervision requires color-only training and temporal source labels')
    if args.source_view_weight and not (args.eventscape_cameras or args.dsec_temporal_cameras):
        raise ValueError('Source-view supervision requires EventScape or DSEC temporal cameras')
    if not np.isfinite(args.rgb_teacher_weight) or args.rgb_teacher_weight < 0:
        raise ValueError('RGB teacher weight must be finite and nonnegative')
    if args.rgb_teacher_image_size != 224 and (not args.rgb_teacher_weight or args.image_size != 504):
        raise ValueError('A 504 RGB teacher grid requires supervised 504 Gaussian training')
    if args.rgb_teacher_weight and (not args.source_view_weight or not args.steps):
        raise ValueError('RGB appearance distillation requires training with source-view supervision')
    if not 0 <= args.ssim_weight <= 1:
        raise ValueError('SSIM weight must be between 0 and 1')
    if args.front_color_weight and (args.head not in GRAY_HEADS or not args.source_raster_weight):
        raise ValueError('Front color supervision requires aligned source labels and a ray gray head')
    for weight in (args.mse_weight,args.gradient_weight,args.front_color_weight):
        if not np.isfinite(weight) or weight<0:
            raise ValueError('Photometric weights must be finite and nonnegative')
    if args.steps < 0 or args.val_limit < 1:
        raise ValueError("Steps must be nonnegative and validation limit must be positive")
    if not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.lpips_weight) or args.lpips_weight < 0:
        raise ValueError('Learning rate must be positive and LPIPS weight nonnegative')
    if args.init_head and (args.geometry != 'predicted' or args.boundary):
        raise ValueError('Head initialization requires predicted geometry without a boundary head')
    if args.metric_boundary_comparison and (args.steps or not args.init_head or not args.known_source_intrinsics):
        raise ValueError('Metric-boundary comparison requires a frozen render head with known intrinsics')
    if args.render_attribute_controls and (args.steps or not args.init_head or not args.known_source_intrinsics):
        raise ValueError('Rendering controls require a frozen render head with known intrinsics')
    if args.ray_view_controls and not (frozen_validation and args.init_head and args.head in LAYER_HEADS
                                       and args.target_offset == 4 and args.dsec_temporal_cameras
                                       and args.eventscape_cameras and args.lpips):
        raise ValueError('Ray-view controls require a frozen two-layer head and fixed mixed validation')
    if args.render_source_color and (not args.render_attribute_controls
                                     or not (args.dsec_temporal_cameras or args.eventscape_cameras)):
        raise ValueError('Source-color control requires the rendering diagnostic with temporal cameras')
    if args.event_source_intensity and not args.render_attribute_controls:
        raise ValueError('Event intensity evaluation requires the rendering diagnostic')
    if args.event_detail_control and not args.event_source_intensity:
        raise ValueError('Event detail controls require precomputed source intensity')
    if args.test_limit is not None and args.test_limit<1:
        raise ValueError('Test limit must be positive')
    if args.source_camera_control and (args.steps or not args.init_head):
        raise ValueError('Source-camera comparison requires evaluation of a frozen trained head')
    if args.refit_training_scale and (not args.steps or args.geometry != 'predicted' or not args.validation_only):
        raise ValueError('Scale refitting requires training frames and validation-only scoring')
    if args.reference_sources and (args.known_source_intrinsics or args.source_camera_control or args.geometry != 'predicted'):
        raise ValueError('Reference source poses require a dedicated predicted-depth run')
    if args.target_pixel_centers and (not (args.reference_sources or args.source_camera_control)
                                      or not (args.dsec_temporal_cameras or args.eventscape_cameras)):
        raise ValueError('Target pixel-center correction requires frozen DSEC/EventScape camera evaluation')
    if args.source_camera_components and not args.source_camera_control:
        raise ValueError('Source-camera components require the full source-camera comparison')
    if args.source_depth_control and (not args.source_camera_control or args.head != 'octree'):
        raise ValueError('Source depth comparison requires the frozen octree camera control')
    if args.known_source_intrinsics and (args.geometry != 'predicted' or args.source_camera_control):
        raise ValueError('Known source intrinsics require predicted geometry and the standard render protocol')
    checkpoint = torch.load(args.geometry_checkpoint, map_location='cpu', weights_only=True)
    eventscape_splits, dsec_splits = {}, {}
    mixed = bool(args.eventscape_cameras and args.dsec_temporal_cameras)
    if args.dsec_temporal_cameras and mixed != bool(args.eventscape_root):
        raise ValueError('Specify --eventscape-root only when mixing DSEC and EventScape')
    if args.mvsec_calibration and args.eventscape_cameras:
        raise ValueError('MVSEC calibration cannot be mixed with EventScape manifests')
    if args.eventscape_cameras:
        from eventscape_gaussian_data import load_camera_splits

        eventscape_splits = load_camera_splits(args.eventscape_cameras)
    if args.dsec_temporal_cameras:
        from dsec_temporal_gaussian_data import load_dsec_camera_splits

        dsec_splits = load_dsec_camera_splits(args.dsec_temporal_cameras)
    test = {}
    if eventscape_splits:
        test['test_eventscape' if mixed else 'test'] = (eventscape_splits['test'],True)
    if dsec_splits:
        test['test_dsec' if mixed else 'test'] = (dsec_splits['test'],False)
    if test:
        if args.train or args.val:
            raise ValueError('Train and val splits come from the camera manifests')
        args.train = [*dsec_splits.get('train',{}),*eventscape_splits.get('train',{})]
        args.val = [*dsec_splits.get('val',{}),*eventscape_splits.get('val',{})]
        if mixed:
            for split in dsec_splits:
                if dsec_splits[split].keys() & eventscape_splits[split].keys():
                    raise ValueError(f'A DSEC and EventScape sequence share a name in {split}')
        if frozen_validation:
            eventscape_splits = {'val': eventscape_splits['val']} if eventscape_splits else {}
            dsec_splits = {'val': dsec_splits['val']} if dsec_splits else {}
            args.train = []
            if set(args.val) & set(checkpoint['config']['train']):
                raise ValueError('Frozen geometry training and validation sequences overlap')
        elif args.steps == 0 and args.init_head is not None:
            eventscape_splits = {'test': eventscape_splits['test']} if eventscape_splits else {}
            dsec_splits = {'test': dsec_splits['test']} if dsec_splits else {}
            args.train, args.val = [], []
    elif args.mvsec_validation_tail:
        args.val = args.train.copy()
    elif not args.train or not args.val:
        raise ValueError('Specify both --train and --val')
    if args.head is None:
        args.head = ('fixed' if args.geometry == 'predicted' and checkpoint['config'].get('cover_train')
                     else 'legacy')
    if args.head != 'legacy' and args.geometry != 'predicted':
        raise ValueError('Fixed and voxel heads use student depth')
    if (args.mvsec_calibration or test) and args.head == 'legacy':
        raise ValueError('Temporal training supports fixed, voxel and octree heads')
    if (args.boundary and args.head != 'octree') or (args.event_leaves and not args.boundary):
        raise ValueError('Boundary-controlled training requires an octree head and temporal weights')
    if args.preserve_boundary_scale and not args.boundary:
        raise ValueError('Scale preservation requires a boundary checkpoint')
    if not np.isfinite(args.event_weight) or args.event_weight < 0:
        raise ValueError('Event loss weight must be finite and nonnegative')
    if args.event_weight and (not args.mvsec_calibration or args.head != 'voxel' or
                              not np.isfinite(args.event_threshold) or args.event_threshold <= 0):
        raise ValueError('Event supervision requires an MVSEC voxel head and a positive threshold')
    if set(args.train)&set(args.val) and not args.mvsec_validation_tail:
        raise ValueError('Specify nonoverlapping training and validation sequences')
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if args.mvsec_calibration is None:
        config.pop('mvsec_calibration')
    if not args.mvsec_validation_tail:
        config.pop('mvsec_validation_tail')
    for key in ('eventscape_cameras','dsec_temporal_cameras','eventscape_root'):
        if config[key] is None:
            config.pop(key)
    for key in ('dsec_span_training', 'dsec_span_sources'):
        if config[key] is None:
            config.pop(key)
    if args.dsec_span_training:
        with args.dsec_span_training.open('rb') as stream:
            config['dsec_span_training_sha256'] = file_digest(stream, 'sha256').hexdigest()
    if not args.dsec_span_replace:
        config.pop('dsec_span_replace')
    if not args.event_weight:
        config.pop('event_weight')
        config.pop('event_threshold')
    if not args.boundary:
        config.pop('boundary')
        config.pop('event_leaves')
    if not args.preserve_boundary_scale:
        config.pop('preserve_boundary_scale')
    if not args.init_head:
        config.pop('init_head')
    if not args.depth_gauge_training:
        config.pop('depth_gauge_training')
    if not args.depth_gauge_render_weight:
        config.pop('depth_gauge_render_weight')
    if not args.depth_gauge_project_render_gradients:
        config.pop('depth_gauge_project_render_gradients')
    if not args.feature_swap:
        config.pop('feature_swap')
    if not args.feature_resolution:
        config.pop('feature_resolution')
    if not args.photometric_oracle:
        config.pop('photometric_oracle')
    if not args.ray_alpha_weight:
        config.pop('ray_alpha_weight')
    if not args.lpips_weight:
        config.pop('lpips_weight')
    for key in ('mse_weight','gradient_weight','front_color_weight','color_head_only','leaf_color_weight','leaf_position_only',
                'gaussian_adapter_only','feature_readout_only','exposure_only','source_raster_only','source_raster_weight',
                'source_event_contrast'):
        if not config[key]:
            config.pop(key)
    if not args.source_view_weight:
        config.pop('source_view_weight')
    if not args.rgb_teacher_weight:
        config.pop('rgb_teacher_weight')
    if args.rgb_teacher_image_size == 224:
        config.pop('rgb_teacher_image_size')
    if not args.source_camera_control:
        config.pop('source_camera_control')
    if not args.target_pixel_centers:
        config.pop('target_pixel_centers')
    if not args.source_camera_components:
        config.pop('source_camera_components')
    if not args.source_depth_control:
        config.pop('source_depth_control')
    if not args.known_source_intrinsics:
        config.pop('known_source_intrinsics')
    for key in ('metric_boundary_comparison','test_limit','event_source_intensity'):
        if config[key] is None:
            config.pop(key)
    if args.test_window is None:
        config.pop('test_window')
    for key in ('appearance_control','validation_only','render_attribute_controls','render_source_color','ray_view_controls',
                'event_detail_control','report_source_depth','report_source_raster','leaf_allocation_study',
                'save_query_rasters'):
        if not config[key]:
            config.pop(key)
    for option in ('reference_sources', 'refit_training_scale', 'fixed_gs_pyramid'):
        if not config[option]:
            config.pop(option)
    if args.image_size == 224:
        config.pop('image_size')
    if args.lr == 3e-4:
        config.pop('lr')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    lock_path = args.out.with_name(args.out.name+'.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.out.exists():
            recorded = json.loads((args.out/'config.json').read_text())
            validation = ([args.out/f'val_{args.steps:06}.json'] if args.steps or frozen_validation else [])
            if not args.validation_only:
                chosen_sequences = {sequence for sequence, _ in args.test_window or ()}
                validation.extend(args.out/f'val_{label}.json' for label, (names, _) in test.items()
                                  if not chosen_sequences or chosen_sequences.intersection(names))
            checkpoint = args.out/'latest.pt'
            if (dict({'head':'legacy'}, **recorded) == config and validation and
                    all(path.is_file() and json.loads(path.read_text()) for path in validation) and
                    (args.steps == 0 or checkpoint.is_file())):
                state = (torch.load(checkpoint,map_location='cpu',weights_only=True)
                         if args.steps else {'step':0})
                if state['step'] == args.steps:
                    print('Using completed run',args.out,flush=True)
                    return
            raise FileExistsError(f'Output already contains another or incomplete run: {args.out}')
        args.out.mkdir()
        torch.manual_seed(args.seed)
        (args.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        with ExitStack() as stack:
            data = {}
            if args.eventscape_cameras:
                from eventscape_gaussian_data import open_gaussian_sequences

                splits = {name: sequences for name, sequences in eventscape_splits.items()
                          if name != 'test' or not args.validation_only}
                data = open_gaussian_sequences(args.eventscape_root or args.root,splits,stack,
                                               target_offset=args.target_offset)
            if args.dsec_temporal_cameras:
                from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence

                for name, split in dsec_splits.items():
                    if name == 'test' and args.validation_only:
                        continue
                    for sequence, cameras in split.items():
                        try:
                            source = DSECTemporalGaussianSequence(args.root,sequence,cameras,
                                                                  target_offset=args.target_offset)
                        except ValueError:
                            if args.target_offset == 2:
                                raise
                            continue
                        data[sequence] = stack.enter_context(closing(source))
                if args.dsec_span_training:
                    from dsec_span_gaussian_data import DSECSpanGaussianSequence, load_span_training

                    cohorts, variants, offsets = load_span_training(
                        args.dsec_span_training, args.dsec_temporal_cameras, dsec_splits['train'])
                    for sequence, cohort in cohorts.items():
                        alias = f'DSEC-span/{sequence}'
                        source = DSECSpanGaussianSequence(args.root, sequence, cohort['anchors'], variants,
                                                          offsets, args.dsec_span_sources == 'varying',
                                                          query_policy=args.dsec_span_queries)
                        data[alias] = stack.enter_context(closing(source))
                        args.train.append(alias)
            if test:
                present = set(data)
                args.train = [name for name in args.train if name in present]
                args.val = [name for name in args.val if name in present]
                for label,(names,native) in list(test.items()):
                    test[label] = ([name for name in names if name in present],native)
            if not test:
                for sequence in dict.fromkeys(args.train+args.val):
                    if args.mvsec_calibration:
                        from mvsec_gaussian_data import MVSECTemporalGaussianSequence

                        source = MVSECTemporalGaussianSequence(args.root,sequence,args.mvsec_calibration)
                    else:
                        source = DSECSequence(args.root,sequence)
                    data[sequence] = stack.enter_context(closing(source))
            run(args,data,checkpoint,test,dsec_splits.get('train', ()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','assets','f3_repository','geometry_checkpoint','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--train',nargs='+')
    parser.add_argument('--val',nargs='+')
    parser.add_argument('--mvsec-validation-tail', type=float, default=0,
                        help='Fraction of one MVSEC training flight to reserve for internal validation')
    parser.add_argument('--geometry',choices=('calibrated','predicted'),required=True)
    parser.add_argument('--head',choices=('legacy','fixed','voxel','octree','octree_pixel',*VISIBILITY_HEADS,*RAY_HEADS,'octree_pixel_center','octree_pixel_fine','octree_pixel_deep','vg2gt','vg2gt_pixel','vg2gt_octree'),
                        help='Defaults to fixed for predicted geometry from full-coverage distillation')
    parser.add_argument('--boundary', type=Path, help='Frozen EventScape temporal boundary checkpoint')
    parser.add_argument('--metric-boundary-comparison',type=Path,help='Evaluate metric and shape-only refinements on fixed test windows')
    parser.add_argument('--test-limit',type=int,help='Limit scored test windows per domain for integration checks')
    parser.add_argument('--reference-sources', action='store_true', help='Use reference source K and poses for the EvGGS comparison')
    parser.add_argument('--refit-training-scale', action='store_true', help='Recompute shared scale on training frames at the requested resolution')
    parser.add_argument('--fixed-gs-pyramid', action='store_true',
                        help='Use the original 224 head pyramid while keeping 504 geometry and camera coordinates')
    parser.add_argument('--image-size',type=int,default=224,choices=(224,504),help='Geometry/head feature resolution; 504 uses 504x378')
    parser.add_argument('--test-window', action='append', nargs=2, metavar=('SEQUENCE', 'START'),
                        help='Replay explicitly selected frozen held-out windows')
    parser.add_argument('--save-query-rasters', action='store_true',
                        help='Retain lossless target, real-event and zero-event rasters in evaluation or terminal validation')
    parser.add_argument('--render-attribute-controls',action='store_true',
                        help='Diagnose target-color oracle and half-scale footprint on evenly sampled test windows')
    parser.add_argument('--ray-view-controls', action='store_true',
                        help='On fixed validation windows, isolate each ray source, footprint and aligned source color')
    parser.add_argument('--render-source-color',action='store_true',
                        help='Also diagnose copying gray from calibrated source images')
    parser.add_argument('--event-source-intensity',type=Path,
                        help='Evaluate intensity inferred from source events using the frozen camera predictions')
    parser.add_argument('--event-detail-control',action='store_true',
                        help='Test source contrast matching and residual event appearance without target colors')
    parser.add_argument('--preserve-boundary-scale', action='store_true')
    parser.add_argument('--event-leaves', action='store_true', help='Use event priority for octree selection')
    parser.add_argument('--lpips',action='store_true',help='Report VGG and AlexNet LPIPS during validation')
    parser.add_argument('--ray-alpha-weight',type=float,default=0.)
    parser.add_argument('--lpips-weight',type=float,default=0.,help='Train with additional VGG LPIPS supervision')
    parser.add_argument('--init-head',type=Path,help='Start from a trained head with identical frozen geometry')
    parser.add_argument('--feature-swap',type=Path,help='Diagnose recurrent DVLT Gaussian features from this donor scene')
    parser.add_argument('--feature-resolution', type=int, choices=(224, 504),
                        help='Use only the projected DVLT taps from another resolution during frozen validation')
    parser.add_argument('--photometric-oracle', action='store_true',
                        help='Measure target-fitted grayscale correction on frozen validation only')
    parser.add_argument('--source-view-weight',type=float,default=0.,
                        help='Weight of the mean photometric loss on the two source RGB views')
    parser.add_argument('--color-head-only', action='store_true',
                        help='Fine-tune only the pixel color predictor of a trained visibility head')
    parser.add_argument('--leaf-position-only', action='store_true',
                        help='Train the within-leaf position readout and freeze other Gaussian attributes')
    parser.add_argument('--gaussian-adapter-only', action='store_true',
                        help='Train the color head and optional subpixel or multiscale adapter')
    parser.add_argument('--feature-readout-only', action='store_true',
                        help='Train only the residuals on the four Gaussian DVLT taps')
    parser.add_argument('--exposure-only', action='store_true',
                        help='Train only the query-independent exposure from the event-built scene')
    parser.add_argument('--source-raster-only', action='store_true',
                        help='Train only the local per-source color residual')
    parser.add_argument('--report-source-raster', action='store_true',
                        help='Score frozen per-source color predictions on aligned validation pixels')
    parser.add_argument('--source-raster-weight', type=float, default=0.,
                        help='Weight on train-only aligned grayscale and gradient supervision')
    parser.add_argument('--source-event-contrast', choices=('control', 'normalized'),
                        help='Log or supervise source-view contrast using the events between the source timestamps')
    parser.add_argument('--depth-gauge-training', choices=DEPTH_GAUGE_ARMS,
                        help='Train only an event-conditioned relative-depth field or shared metric multiplier')
    parser.add_argument('--depth-gauge-render-weight', type=float, default=0.,
                        help='Add query photometric supervision while training the chosen depth readout')
    parser.add_argument('--depth-gauge-project-render-gradients', action='store_true',
                        help='Remove rendering gradients that oppose the relative-depth objective')
    parser.add_argument('--report-source-depth',action='store_true',
                        help='Include source depth metrics and explicit camera frame IDs in temporal evaluation')
    parser.add_argument('--leaf-allocation-study', action='store_true',
                        help='Compare budget-matched activity and temporal-entropy leaf allocation')
    parser.add_argument('--leaf-color-weight',type=float,default=0.,
                        help='Supervise visible leaf gray using the calibrated source frames')
    parser.add_argument('--rgb-teacher-image-size', type=int, choices=(224,504), default=224,
                        help='Input width for frozen RGB feature supervision')
    parser.add_argument('--rgb-teacher-weight',type=float,default=0.,
                        help='Training-only weight of DVLT RGB encoder token loss on the two source renders')
    parser.add_argument('--source-camera-control',action='store_true',
                        help='Compare predicted and calibrated source cameras and report alpha coverage')
    parser.add_argument('--target-pixel-centers', action='store_true',
                        help='Use half-integer raster pixel centers for frozen evaluation on DSEC/EventScape')
    parser.add_argument('--source-camera-components',action='store_true',
                        help='Also compare calibrated intrinsics and poses separately for real events')
    parser.add_argument('--source-depth-control',action='store_true',
                        help='Replace measured source depth with camera and feature inputs held fixed')
    parser.add_argument('--target-offset',type=int,choices=(2,4,6,8),default=2,
                        help='Target frame offset from the first source; 2 is the midpoint, 4 extrapolates')
    parser.add_argument('--known-source-intrinsics',action='store_true',
                        help='Use sensor intrinsics and event-predicted source poses in training and evaluation')
    parser.add_argument('--lr',type=float,default=3e-4)
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument('--mvsec-calibration',type=Path,
                         help='Train from temporal windows of the left MVSEC camera')
    parser.add_argument('--eventscape-cameras',type=Path,
                         help='Train from EventScape RGB-D camera manifests (train/val/test.json)')
    parser.add_argument('--eventscape-root',type=Path,help='EventScape archive root in mixed training')
    dataset.add_argument('--dsec-temporal-cameras',type=Path,
                         help='Train from DSEC temporal RGB-D camera manifests (train/val/test.json)')
    parser.add_argument('--dsec-span-training', type=Path,
                         help='Add matched, training-only DSEC anchors with paired source spans')
    parser.add_argument('--dsec-span-sources', choices=('short', 'varying'),
                         help='Second-event source policy for the matched anchors')
    parser.add_argument('--dsec-span-replace', action='store_true',
                         help='Replace equally spaced original DSEC windows with the paired anchors')
    parser.add_argument('--dsec-span-queries', choices=('near', 'far'),
                        help='Select the paired lower- or higher-parallax query on identical sources')
    parser.add_argument('--train-reference-gauge', action='store_true',
                        help='Use reference source and query translations in the predicted depth gauge at training')
    parser.add_argument('--event-weight',type=float,default=0.,
                        help='Weight for target-side native-pixel event supervision during MVSEC voxel-head training')
    parser.add_argument('--event-threshold',type=float,default=.1,
                        help='Effective symmetric threshold in log APS intensity units')
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--ssim-weight',type=float,default=.2)
    parser.add_argument('--mse-weight',type=float,default=0.)
    parser.add_argument('--front-color-weight',type=float,default=0.,
                        help='Supervise final front Gaussian intensity on supported source rays')
    parser.add_argument('--gradient-weight',type=float,default=0.)
    parser.add_argument('--save-every',type=int,default=0,
                        help='Also keep step_XXXXXX.pt every N optimizer steps')
    parser.add_argument('--seed',type=int,default=10)
    parser.add_argument('--val-limit',type=int,default=24)
    parser.add_argument('--validation-only',action='store_true',help='Keep test sets unopened for evaluation during model selection')
    parser.add_argument('--appearance-control',action='store_true',help='Zero direct appearance inputs with event geometry held fixed')
    main(parser.parse_args())
