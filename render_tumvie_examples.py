"""Render EPF from two left-event packets at held-out TUM-VIE visual timestamps."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from dsec_data import camera_matrix, resize_intrinsics
from evaluate_tumvie_trajectory import extrinsic, packet
from event_dvlt import EventDVLT, load_scene_weights, render, voxelize


@torch.inference_mode()
def evaluate(args):
    track = json.loads(args.trajectory.read_text())
    sequence = track['sequence']
    timestamps = dict(zip(track['frames'],track['timestamps_us'],strict=True))
    camera_poses = dict(zip(track['frames'],np.asarray(track['pose_reference']),strict=True))
    calibration_path = args.prepared/f'camera-calibration{args.calibration}.json'
    calibration = json.loads(calibration_path.read_text())['value0']
    event_from_visual = np.linalg.solve(extrinsic(calibration['T_imu_cam'][2]),
                                       extrinsic(calibration['T_imu_cam'][0]))
    native = [camera_matrix([calibration['intrinsics'][i]['intrinsics'][k] for k in ('fx','fy','cx','cy')])
              for i in (0,2)]
    visual_size,event_size = [tuple(calibration['resolution'][i]) for i in (0,2)]
    event_d = np.array([calibration['intrinsics'][2]['intrinsics'][f'k{i}'] for i in range(1,5)])
    event_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(native[1],event_d,event_size,
                                                                  np.eye(3),balance=.5)
    model = EventDVLT(args.assets).cuda().eval()
    steps, f3 = load_scene_weights(model,torch.load(args.weights,map_location='cpu',weights_only=True))
    if f3:
        raise ValueError('The TUM-VIE evaluation expects the no-F³ geometry backbone')
    def gpu(values):
        return torch.as_tensor(values,device='cuda',dtype=torch.float32)

    source_k = gpu(resize_intrinsics(event_k,event_size,(224,168)))[None,None].expand(1,2,-1,-1)
    target_k = resize_intrinsics(native[0],visual_size,(640,480))
    target_k[:2,2] += .5
    target_k = gpu(target_k)[None]
    scene = args.prepared/sequence
    frames = scene/'left_images_undistorted'
    images = sorted(frames.glob('*.jpg'))
    image_times = np.loadtxt(frames/'image_timestamps_left.txt')
    if len(images)!=len(image_times) or any(
            not np.isclose(image_times[i],t,rtol=0,atol=1e-6) for i,t in timestamps.items()):
        raise ValueError('Prepared visual frames and tracked timestamps disagree')
    if any(i not in timestamps for center in args.targets for i in (center-2,center,center+2)):
        raise ValueError('Targets require both source indices within the tracked trajectory')
    args.out.mkdir(parents=True,exist_ok=True)
    rows = []
    with h5py.File(scene/f'{sequence}-events_left.h5') as stream:
        milliseconds = stream['ms_to_idx'][:]
        for center in args.targets:
            sources = (center-2,center+2)
            origin = camera_poses[sources[0]]
            query = gpu(np.linalg.solve(origin,camera_poses[center] @ event_from_visual))[None]
            reference = gpu(np.linalg.solve(origin,np.stack([camera_poses[i] for i in sources])))[None]
            values = [voxelize(packet(stream['events'],milliseconds,int(np.ceil(timestamps[i])),50000,
                                      native[1],event_d,event_k,event_size)) for i in sources]
            vox = torch.stack(values)[None].cuda()
            field = vox.new_zeros((1,2,32,96,128))
            target = cv2.imread(str(images[center]),cv2.IMREAD_GRAYSCALE)
            if target is None:
                raise FileNotFoundError(images[center])
            panes = [cv2.resize(target,(640,480),interpolation=cv2.INTER_AREA)]
            timings = {}
            for name, events, poses in (('predicted',vox,None),('reference',vox,reference),
                                         ('zero',torch.zeros_like(vox),None)):
                torch.cuda.synchronize()
                start = perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    cloud = model(events,field,steps=steps,source_cameras=(source_k,poses))
                image = render(cloud,query,target_k)[0].clamp(0,1)
                torch.cuda.synchronize()
                timings[name] = perf_counter()-start
                panes.append(image.mul(255).round().byte().cpu().numpy())
            file = f'frame{center:06}.png'
            if not cv2.imwrite(str(args.out/file),np.hstack(panes)):
                raise OSError(f'Could not write {file}')
            rows.append(dict(target=center,sources=sources,timestamp_us=timestamps[center],file=file,
                             forward_and_render_seconds=timings))
    report = dict(sequence=sequence,calibration=args.calibration,source_event_window_ms=50,
                  calibration_sha256=sha256(calibration_path.read_bytes()).hexdigest(),
                  trajectory_sha256=sha256(args.trajectory.read_bytes()).hexdigest(),
                  panel_columns=['visual_target','predicted_pose','reference_pose','zero_events'],
                  weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),rows=rows)
    (args.out/'previews.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','assets','weights','trajectory','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--targets',nargs='+',type=int,default=(53,60,70,80,87))
    parser.add_argument('--calibration',choices=('A','B'),default='A')
    evaluate(parser.parse_args())
