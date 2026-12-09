"""Compare Town05 geometry on the same RGB-D camera references."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate

from dsec_data import resize_intrinsics
from dvlt.common.geometry import umeyama_alignment
from dvlt.common.rays import rays_to_pose
from dvlt.metric.pose import compute_pose_metrics
from evaluate_dsec_geometry import align_pointmap, lift
from evaluate_eventscape_depth import depth_scores
from event_dvlt import EventDVLT, load_rgb, voxelize
from eventscape_data import EventScapeArchive, EventScapeSequence
from eventscape_gaussian_data import NATIVE_K
from pointcloud_metrics import pointcloud_scores
from qk_band_adapter import STUDY_ARMS as QK_ARMS, check_frozen_adapters


def depth_for_scoring(raw, shape):
    estimate = raw['depth'][0].permute(0, 3, 1, 2).float()
    if estimate.shape[-2:] != shape:
        estimate = interpolate(estimate, size=shape, mode='bilinear', align_corners=False)
    return estimate[:, 0]


def scores(raw, depth, reference_pose, reference_k, valid, calibrated_points=False):
    estimate = depth_for_scoring(raw, depth.shape[-2:])
    rays = raw['rays'].float()
    height, width = raw['depth'].shape[-3:-1]
    poses, intrinsics = rays_to_pose(rays,torch.ones_like(rays[...,0]),height,width,14)
    poses = torch.linalg.solve(poses[0,0],poses[0])
    intrinsics = intrinsics[0]
    if (height, width) != depth.shape[-2:]:
        score_h, score_w = depth.shape[-2:]
        ratio = intrinsics.new_tensor([score_w / width, score_h / height])
        intrinsics = intrinsics.clone()
        intrinsics[:, :2, :2] *= ratio[:, None]
        intrinsics[:, :2, 2] = (intrinsics[:, :2, 2] + .5) * ratio - .5
    fitted = [(lift(z,k)[mask] @ cam[:3,:3].T + cam[:3,3])
              for z,k,cam,mask in zip(estimate,intrinsics,poses,valid,strict=True)]
    reference = [(lift(z,reference_k)[mask] @ cam[:3,:3].T + cam[:3,3])
                 for z,cam,mask in zip(depth,reference_pose,valid,strict=True)]
    target = torch.cat(reference)
    aligned = align_pointmap(torch.cat(fitted),target)
    norm = target.norm(dim=-1).clamp_min(1e-8)
    point_error = (aligned-target).norm(dim=-1) / norm
    calibrated = {}
    if calibrated_points:
        points = torch.cat([lift(z, reference_k)[mask] @ cam[:3, :3].T + cam[:3, 3]
                            for z, cam, mask in zip(estimate, poses, valid, strict=True)])
        error = (align_pointmap(points, target) - target).norm(dim=-1) / norm
        calibrated = dict(calibrated_point_absrel=float(error.mean()),
                          calibrated_point_inlier25=float((error < .25).float().mean()))
    xyz, target_xyz = poses[:,:3,3].double(), reference_pose[:,:3,3].double()
    rotation, translation, scale = umeyama_alignment(xyz.T,target_xyz.T)
    offset = scale*(xyz @ rotation.T)+translation-target_xyz
    angles = compute_pose_metrics(poses.double(),reference_pose.double(),thresholds=(3,20,30))
    values,labels = estimate[valid],depth[valid]
    return dict(**depth_scores(values,labels), **calibrated,
                unscaled_absrel=float(((values-labels).abs()/labels).mean()),
                unscaled_delta1=float((torch.maximum(values/labels,labels/values)<1.25).float().mean()),
                **pointcloud_scores(aligned.cpu().numpy(),target.cpu().numpy()),
                ate_m=float(offset.square().sum(-1).mean().sqrt()),
                point_absrel=float(point_error.mean()),
                point_inlier25=float((point_error<.25).float().mean()),
                **{f'pose_auc{a}':float(angles[f'Auc_{a}']) for a in (3,20,30)})


@torch.inference_mode()
def evaluate(args, archive, manifest):
    width = args.width
    image_size = (width * 3 // 4, width)
    teacher = load_rgb(args.assets) if not (args.matched_depth_study or args.original_only or args.qk_original) else None
    if teacher is not None:
        teacher.inference_steps = 16
    student = EventDVLT(args.assets).cuda().eval()
    checkpoints = ({'depth_supervised':args.direct,'depth_with_rgb_teacher':args.realm}
                   if args.matched_depth_study else {'direct':args.direct,'realm':args.realm})
    if args.original_only:
        checkpoints = {'realm': args.realm}
    if args.qk_original:
        checkpoints = dict(original=args.qk_original, lowpass=args.direct, highpass=args.realm)
    if args.saag is not None:
        checkpoints['saag'] = args.saag
    states = {arm:torch.load(path,map_location='cpu',weights_only=True)
              for arm,path in checkpoints.items()}
    expected = {name for name,p in student.named_parameters() if p.requires_grad
                and not name.startswith(('gs_head.','geometry_features.','field_features.','event_adapter.'))
                and name != 'log_metric_scale'}
    for arm,state in states.items():
        band = arm if args.qk_original and arm != 'original' else None
        expected_steps = state['config']['schedule_steps'] if args.matched_depth_study or band else 20000
        original_keys = {key for key in state['model'] if not key.startswith('qk_adapter.')}
        if (state['config']['f3'] or original_keys != expected or state['step'] != expected_steps
                or state['config'].get('qk_band') != band
                or (band is None and set(state['model']) != expected)):
            raise ValueError('Unexpected adapters or incomplete EventScape geometry checkpoint')
        if band is not None:
            check_frozen_adapters(states['original']['model'], state['model'], band)
        if set(archive.sequences).intersection(state['config']['train']):
            raise ValueError('EventScape training and test sequences overlap')
    k = torch.as_tensor(resize_intrinsics(NATIVE_K,(512,256),(224,168)),
                        device='cuda',dtype=torch.float32)
    rows = []
    for name,cameras in manifest['sequences'].items():
        source = EventScapeSequence(archive,name)
        for start,clips in cameras.items():
            indices = range(int(start),int(start)+18)
            poses = torch.as_tensor(np.stack([np.eye(4)]+[np.asarray(item['c2w']) for item in clips]),
                                    device='cuda',dtype=torch.float32)
            if poses.shape != (18,4,4):
                raise ValueError(f'Expected 18 accepted cameras in {name}/{start}')
            packets,frames = zip(*(source.frame(i) for i in indices),strict=True)
            reference = [cv2.resize(source.depth(i),(224,168),interpolation=cv2.INTER_NEAREST_EXACT)
                         for i in indices]
            reference = torch.as_tensor(np.stack(reference),device='cuda')
            rgb = torch.as_tensor(np.stack(frames),device='cuda')[None].permute(0,1,4,2,3).float()/255
            voxels = torch.stack([voxelize(packet) for packet in packets])[None].cuda()
            field = voxels.new_zeros((1,18,32,96,128))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw = {'teacher':teacher.forward_inference(rgb)} if teacher else {}
                for arm,state in states.items():
                    student.configure_qk_band(state['config'].get('qk_band'))
                    student.load_state_dict(state['model'],strict=False)
                    tokens,pos,_ = student.geometry(voxels,field,steps=16,image_size=image_size)
                    raw[arm] = student.backbone._decode(tokens,*image_size,1,18,pos)
            valid = (reference > 0) & (reference <= 200)
            for output in raw.values():
                estimate = depth_for_scoring(output, reference.shape[-2:])
                valid &= torch.isfinite(estimate) & (estimate > 0)
            if valid.sum()<16:
                raise ValueError(f'Insufficient common depth support in {name}/{start}')
            row = dict(sequence=name,start=int(start),valid_pixels=int(valid.sum()))
            row.update({arm:scores(output,reference,poses,k,valid,calibrated_points=width == 504)
                        for arm,output in raw.items()})
            rows.append(row)
            if args.limit and len(rows)==args.limit:
                return rows
        print(name,len(rows),'windows scored',flush=True)
    return rows


def summarize(rows):
    direction = dict(absrel=-1,delta1=1,ate_m=-1,point_absrel=-1,point_inlier25=1,
                     pose_auc3=1,pose_auc20=1,pose_auc30=1,cloud_accuracy_m=-1,
                     cloud_completeness_m=-1)
    study = 'depth_supervised' in rows[0]
    qk_study = all(arm in rows[0] for arm in QK_ARMS)
    if qk_study:
        direction.update(unscaled_absrel=-1, unscaled_delta1=1)
        arms = QK_ARMS
    elif study:
        direction.update(unscaled_absrel=-1,unscaled_delta1=1)
        arms = ('depth_supervised','depth_with_rgb_teacher')
    else:
        arms = tuple(arm for arm in ('teacher','direct','saag','realm') if arm in rows[0])
        if arms == ('realm',):
            direction.update(unscaled_absrel=-1,unscaled_delta1=1)
            if 'calibrated_point_absrel' in rows[0]['realm']:
                direction.update(calibrated_point_absrel=-1, calibrated_point_inlier25=1)
    nc = 'cloud_normal_consistency'
    normal_rows = [row for row in rows if all(row[arm][nc] is not None for arm in arms)]
    if normal_rows:
        direction[nc] = 1
    summary = {arm:{metric:fmean(row[arm][metric] for row in (normal_rows if metric == nc else rows))
                    for metric in direction} for arm in arms}
    def relative(before, after):
        changes = {}
        for metric,sign in direction.items():
            baseline,estimate = (summary[arm][metric] for arm in (before,after))
            changes[metric] = 100*sign*(estimate-baseline)/abs(baseline) if baseline else None
        return changes

    report = dict(summary=summary,cloud_normal_windows=len(normal_rows))
    if qk_study:
        report['highpass_vs_lowpass_improvement_pct'] = relative('lowpass', 'highpass')
        report['highpass_vs_original_improvement_pct'] = relative('original', 'highpass')
    elif study:
        report['rgb_teacher_improvement_pct'] = relative(*arms)
    elif 'direct' in arms and 'realm' in arms:
        report['realm_vs_direct_improvement_pct'] = relative('direct','realm')
    if 'saag' in arms:
        report['saag_vs_direct_improvement_pct'] = relative('direct','saag')
        report['realm_vs_saag_improvement_pct'] = relative('saag','realm')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','assets','cameras','direct','realm','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--saag',type=Path,help='Evaluate the SAAG-only checkpoint on the same support')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--matched-depth-study',action='store_true',help='Treat the two checkpoints as a paired depth-supervision ablation')
    mode.add_argument('--original-only', action='store_true',
                      help='Evaluate only the original REALM checkpoint, including unscaled depth')
    mode.add_argument('--qk-original', type=Path, help='Add original baseline when the two checkpoints are lowpass and highpass')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--width', type=int, choices=(224, 504), default=224)
    args = parser.parse_args()
    if (args.matched_depth_study or args.qk_original) and args.saag:
        parser.error('The matched depth study expects exactly two student checkpoints')
    if args.original_only and (args.matched_depth_study or args.saag or args.direct != args.realm):
        parser.error('For the single-checkpoint evaluation, supply the same REALM checkpoint in both slots')
    if args.width == 504 and not args.original_only:
        parser.error('The 504 protocol evaluates the frozen REALM student')
    manifest = json.loads(args.cameras.read_text())
    with closing(EventScapeArchive(args.archive)) as archive:
        rows = evaluate(args,archive,manifest)
    if not rows or (args.limit is None and len(rows) != manifest['windows']):
        raise ValueError('Expected all independently validated reference windows')
    report = dict(clip_views=18,recurrent_steps=16,max_depth_m=200,windows=len(rows),
                  candidate_windows=manifest['attempted'],camera_reference=manifest['reference'],
                  pointmap_grid=[224,168],**summarize(rows),rows=rows)
    if args.width == 504:
        report['geometry_input_grid'] = [504, 378]
        report['sha256'] = {}
        paths = {'student': args.realm, 'reference_cameras': args.cameras}
        if args.limit is None:
            paths['town05_archive'] = args.archive
        for name, path in paths.items():
            with path.open('rb') as stream:
                report['sha256'][name] = file_digest(stream, 'sha256').hexdigest()
    if args.qk_original:
        report['checkpoint_sha256'] = {}
        for arm, path in zip(QK_ARMS, (args.qk_original, args.direct, args.realm), strict=True):
            with path.open('rb') as stream:
                report['checkpoint_sha256'][arm] = file_digest(stream, 'sha256').hexdigest()
    temporary = args.out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.out)
