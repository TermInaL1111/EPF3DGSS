"""Evaluate a stitched Event-DVLT trajectory on the official TUM-VIE left-event stream."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tarfile import open as open_tar
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
import torch

from dsec_data import camera_matrix, indexed_lower_bound
from dvlt.common.geometry import umeyama_alignment
from dvlt.common.rays import rays_to_pose
from event_dvlt import EventDVLT, voxelize


def extrinsic(values):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_quat([values[k] for k in ('qx','qy','qz','qw')]).as_matrix()
    pose[:3,3] = [values[k] for k in ('px','py','pz')]
    return pose


def reference_trajectory(mocap, timestamps, imu_from_marker, imu_from_camera):
    """The distributed pose timestamps are already in the sequence time base."""
    markers = np.broadcast_to(np.eye(4),(len(mocap),4,4)).copy()
    markers[:,:3,:3] = Rotation.from_quat(mocap[:,4:]).as_matrix()
    markers[:,:3,3] = mocap[:,1:4]
    cameras = markers @ np.linalg.solve(imu_from_marker,imu_from_camera)
    poses = np.broadcast_to(np.eye(4),(len(timestamps),4,4)).copy()
    poses[:,:3,:3] = Slerp(mocap[:,0],Rotation.from_matrix(cameras[:,:3,:3]))(timestamps).as_matrix()
    poses[:,:3,3] = CubicSpline(mocap[:,0],cameras[:,:3,3],extrapolate=False)(timestamps)
    if not np.isfinite(poses).all():
        raise ValueError('Reference trajectory does not cover the requested frames')
    return poses


def packet(events, milliseconds, endpoint, window, k, distortion, projection, size):
    time = events['t']
    lo,hi = (indexed_lower_bound(time,milliseconds,value) for value in (endpoint-window,endpoint))
    if lo==hi:
        raise ValueError(f'No events preceding TUM-VIE timestamp {endpoint}')
    sl = slice(lo,hi)
    points = np.column_stack((events['x'][sl],events['y'][sl])).astype(np.float64)[:,None]
    xy = cv2.fisheye.undistortPoints(points,k,distortion,P=projection)[:,0]
    xy = (xy+.5)*np.array([640,480])/size-.5
    return np.column_stack((xy,time[sl].astype(np.float64)-endpoint,events['p'][sl])).T


def append_clip(trajectory, incoming, start):
    if start==0:
        return incoming.copy(),1.
    shared = len(trajectory)-start
    if shared<3 or shared>=len(incoming):
        raise ValueError('Trajectory stitching requires at least three overlap frames and new estimates')
    anchor = trajectory[start:]
    local = incoming[:shared]
    # Absolute orientations carry gauge information even for near-linear motion.
    rotations = anchor[:,:3,:3] @ local[:,:3,:3].transpose(0,2,1)
    rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    xyz = incoming[:,:3,3] @ rotation.T
    predicted, previous = xyz[:shared], anchor[:,:3,3]
    centered = predicted-predicted.mean(axis=0)
    variance = np.square(centered).sum()
    scale = (centered*(previous-previous.mean(axis=0))).sum()/max(variance,1e-12)
    if not np.isfinite(scale) or scale<=0:
        raise ValueError(f'Clip at {start} has no positive overlap scale')
    offset = previous.mean(axis=0)-scale*predicted.mean(axis=0)
    transformed = incoming[shared:].copy()
    transformed[:,:3,3] = scale*xyz[shared:]+offset
    transformed[:,:3,:3] = rotation @ transformed[:,:3,:3]
    return np.concatenate((trajectory,transformed)),float(scale)


@torch.inference_mode()
def evaluate(args):
    scene = args.root/args.sequence
    camera = json.loads((args.root/f'camera-calibration{args.calibration}.json').read_text())['value0']
    mocap_calib = json.loads((args.root/f'mocap-imu-calibration{args.calibration}.json').read_text())['value0']
    with open_tar(scene/f'{args.sequence}-vi_gt_data.tar.gz') as archive:
        with archive.extractfile('left_images/image_timestamps_left.txt') as stream:
            timestamps = np.loadtxt(stream)
        with archive.extractfile('mocap_data.txt') as stream:
            mocap = np.loadtxt(stream)
    frames = np.arange(args.start,args.stop)
    times = timestamps[frames]
    reference = reference_trajectory(mocap,times,extrinsic(mocap_calib['T_imu_marker']),
                                     extrinsic(camera['T_imu_cam'][2]))
    values = camera['intrinsics'][2]['intrinsics']
    k = camera_matrix([values[key] for key in ('fx','fy','cx','cy')])
    distortion = np.array([values[f'k{i}'] for i in range(1,5)])
    size = tuple(camera['resolution'][2])
    projection = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k,distortion,size,np.eye(3),balance=.5)

    model = EventDVLT(args.assets).cuda().eval()
    state = torch.load(args.geometry,map_location='cpu',weights_only=True)
    expected = {name for name,p in model.named_parameters() if p.requires_grad
                and not name.startswith(('gs_head.','geometry_features.','field_features.','event_adapter.'))
                and name!='log_metric_scale'}
    if state['config']['f3'] or set(state['model'])!=expected:
        raise ValueError('Expected the frozen, no-F³ EventScape geometry checkpoint')
    model.load_state_dict(state['model'],strict=False)
    windows = []
    trajectory = None
    views = min(18,len(frames))
    starts = sorted({*range(0,len(frames)-views+1,9),len(frames)-views})
    with h5py.File(scene/f'{args.sequence}-events_left.h5') as stream:
        events = stream['events']
        milliseconds = stream['ms_to_idx'][:]
        for start in starts:
            tensors = [voxelize(packet(events,milliseconds,int(np.ceil(end)),50000,k,distortion,projection,size))
                       for end in times[start:start+views]]
            voxel = torch.stack(tensors)[None].cuda()
            torch.cuda.synchronize()
            elapsed = perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                tokens,pos,_ = model.geometry(voxel,voxel.new_zeros((1,views,32,96,128)),steps=16)
                raw = model.backbone._decode(tokens,168,224,1,views,pos)
            rays = raw['rays'].float()
            pose,_ = rays_to_pose(rays,torch.ones_like(rays[...,0]),168,224,14)
            torch.cuda.synchronize()
            elapsed = perf_counter()-elapsed
            trajectory,scale = append_clip(trajectory,pose[0].cpu().double().numpy(),start)
            windows.append(dict(start_frame=int(frames[start]),views=views,overlap_scale=scale,
                                forward_seconds=elapsed))
    if trajectory.shape != reference.shape:
        raise ValueError('Stitched trajectory does not cover every requested frame')
    prediction = torch.from_numpy(trajectory[:,:3,3])
    target = torch.from_numpy(reference[:,:3,3])
    rotation,shift,scale = umeyama_alignment(prediction.T,target.T)
    aligned = scale*(prediction @ rotation.T)+shift
    residuals = (aligned-target).norm(dim=-1)
    return dict(sequence=args.sequence, event_camera='left', geometry_checkpoint=str(args.geometry),
                geometry_checkpoint_sha256=sha256(args.geometry.read_bytes()).hexdigest(),
                reference='TUM-VIE motion capture, left event camera extrinsic; Sim(3) at scoring only',
                packet_ms=50, recurrent_steps=16, stitch='overlap-only pose and scale', windows=windows,
                ate_m=float(residuals.square().mean().sqrt()), fit_scale=float(scale),
                frames=frames.tolist(), timestamps_us=times.tolist(), pose_reference=reference.tolist(),
                pose_prediction=trajectory.tolist(), errors_m=residuals.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','assets','geometry','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--sequence',default='mocap-desk2')
    parser.add_argument('--calibration',choices=('A','B'),default='A')
    parser.add_argument('--start',type=int,default=50)
    parser.add_argument('--stop',type=int,default=90)
    args = parser.parse_args()
    if args.start < 0 or args.stop-args.start < 3:
        parser.error('The trajectory requires at least three frames')
    report = evaluate(args)
    temporary = args.out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.out)
    print(f'{args.sequence}: {len(report["frames"])} frames, ATE {report["ate_m"]:.4f} m')
