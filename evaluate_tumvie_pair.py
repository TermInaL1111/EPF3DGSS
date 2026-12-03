"""Render the locked TUM-VIE targets from common fitted left-event intervals."""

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
from evaluate_inceventgs_pair import hash_file, inc_cloud, query_in_method_frame, render, score_views, similarity


def load_common_inputs(root, prepared, protocol, fit, track):
    sequence = protocol['sequence']
    frames = protocol['fit_frames']
    if fit['frames'] != frames or track['sequence'] != sequence:
        raise ValueError('The saved source audit does not describe the locked sequence')
    times = np.asarray(fit['timestamps_s'])
    if not np.array_equal(np.asarray(track['timestamps_us'])[:len(frames)] / 1e6, times):
        raise ValueError('The fitted source timestamps differ from the reference')

    scene = root / sequence
    camera_file = root / f'camera-calibration{protocol["calibration"]}.json'
    if hash_file(camera_file) != protocol['raw_calibration_sha256']:
        raise ValueError('TUM-VIE calibration changed')
    event_calibration = json.loads(camera_file.read_bytes())['value0']
    values = event_calibration['intrinsics'][2]['intrinsics']
    event_k = camera_matrix([values[key] for key in ('fx', 'fy', 'cx', 'cy')])
    distortion = np.array([values[f'k{i}'] for i in range(1, 5)], np.float32)
    size = tuple(event_calibration['resolution'][2])
    rectified = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        event_k, distortion, size, np.eye(3), balance=.5).astype(np.float32)

    poses = np.asarray(track['pose_reference'])
    references = np.linalg.solve(poses[0], poses[1:len(frames)])
    width, height = protocol['target_size_wh']
    images = []
    for row in protocol['targets']:
        image = prepared / sequence / 'left_images_undistorted' / f'{row["frame"]:05d}.jpg'
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        if sha256(gray).hexdigest() != row['target_gray_u8_sha256']:
            raise ValueError(f'Target grayscale differs at frame {row["frame"]}')
        images.append(gray)
    bounds = protocol['fit_event_bounds']
    first, stop = bounds['first_index'], bounds['stop_index_exclusive']
    packets = []
    with h5py.File(scene / f'{sequence}-events_left.h5') as stream:
        source = stream['events']
        time_s = source['t'][first:stop].astype(np.float32) / 1e6
        edges = np.searchsorted(time_s, times.astype(np.float32))
        for frame, low, high, check in zip(frames[1:], edges[:-1], edges[1:], fit['packets'], strict=True):
            sl = slice(first + low, first + high)
            x, y = source['x'][sl], source['y'][sl]
            polarity = source['p'][sl].astype(np.float32) * 2 - 1
            raw = np.column_stack((x, y, time_s[low:high], polarity))
            if (len(raw) != check['events'] or frame != check['frame']
                    or sha256(raw).hexdigest() != check['sha256']):
                raise ValueError(f'Raw packet differs from the IncEventGS loader at frame {frame}')
            # Match the source intrinsics with the event pixel coordinates that EPF voxelizes.
            xy = cv2.fisheye.undistortPoints(raw[:, None, :2].copy(), event_k, distortion, P=rectified)[:, 0]
            xy = (xy.astype(np.float64) + .5) * (np.array([640, 480]) / size) - .5
            packets.append(np.column_stack((xy, raw[:, 2:])).T)
    return packets, resize_intrinsics(rectified, size, (224, 168)), references, np.stack(images)


def epf_scenes(args, packets, matrix):
    from event_dvlt import EventDVLT, load_scene_weights, voxelize

    matrix = torch.as_tensor(matrix, device='cuda', dtype=torch.float32)
    intrinsics = matrix[None, None].expand(1, len(packets), 3, 3)
    batch = torch.stack([voxelize(packet) for packet in packets])[None].cuda()
    model = EventDVLT(args.assets).cuda().eval()
    steps, use_f3 = load_scene_weights(model, torch.load(args.epf_weights, weights_only=True, map_location='cpu'))
    if use_f3:
        raise ValueError('Shared TUM-VIE input requires the no-F³ model')
    field = batch.new_zeros((1, len(packets), 32, 96, 128))
    for name in ('epf', 'epf_zero'):
        if name == 'epf_zero':
            batch.zero_()
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scene = model(batch, field, steps=steps, source_cameras=(intrinsics, None), return_geometry=True)
        torch.cuda.synchronize()
        duration = perf_counter() - start
        poses = scene['fitted_c2w'][0]
        poses = torch.linalg.solve(poses[:1], poses).clone()
        poses[:, :3, 3] *= scene['metric_scale']
        cloud = tuple(scene[key][0].float() for key in ('centers', 'quats', 'scales', 'opacity', 'gray'))
        del scene
        yield name, cloud, dict(packed=False, eps2d=.25), poses.double().cpu().numpy(), duration


@torch.inference_mode()
def evaluate(args):
    protocol = json.loads(args.protocol.read_bytes())
    audit_path = args.workspace / 'upstream_fit_audit.json'
    fit = json.loads(audit_path.read_bytes())
    if hash_file(args.trajectory) != protocol['archived_trajectory_sha256']:
        raise ValueError('The tracking reference changed')
    track = json.loads(args.trajectory.read_bytes())
    packets, source_k, reference, images = load_common_inputs(args.root, args.prepared, protocol, fit, track)
    print(f'Verified {len(packets)} event packets and {len(images)} targets', flush=True)
    if args.mode == 'check':
        return
    if args.mode == 'epf-smoke':
        for name, cloud, options, prediction, seconds in epf_scenes(args, packets, source_k):
            if name == 'epf':
                scale, rotation, translation, _ = similarity(prediction, reference)
            queries = np.asarray([row['visual_c2w_in_first_event'] for row in protocol['targets']])
            queries = query_in_method_frame(queries, rotation, translation, scale)
            preview = render(cloud, options, queries, np.asarray(protocol['visual_raster_projection']),
                             *protocol['target_size_wh'])
            if not torch.isfinite(preview).all():
                raise ValueError(f'{name} smoke has nonfinite renders')
            print(name, len(cloud[0]), tuple(preview.shape), round(seconds, 3), flush=True)
        return
    from image_metrics import PerceptualMetrics

    state_path = args.workspace / 'event_only' / 'scene.pt'
    config_path = args.workspace / 'tumvie_config.yaml'
    state = torch.load(state_path, weights_only=True, map_location='cpu')
    if state['config_sha256'] != fit['fit_config_sha256'] or hash_file(config_path) != fit['fit_config_sha256']:
        raise ValueError('The IncEventGS scene was fitted with a different configuration')
    source_ids = [state['frames'].index(i) for i in range(1, len(fit['frames']))]
    if not np.allclose(np.array(state['timestamps'])[source_ids], fit['timestamps_s'][1:], rtol=0, atol=.0002):
        raise ValueError('Saved IncEventGS poses do not use the fitted event timestamps')
    width, height = protocol['target_size_wh']
    target = torch.from_numpy(images).cuda()
    queries = np.asarray([row['visual_c2w_in_first_event'] for row in protocol['targets']])
    intrinsics = np.asarray(protocol['visual_raster_projection'])
    rows = [dict(frame=row['frame'], timestamp_us=row['timestamp_us'], scores={}) for row in protocol['targets']]
    perceptual = PerceptualMetrics('cuda')
    raw = {'target': images}
    panels = [target.float()/255]
    metrics = {}
    inc, inc_options = inc_cloud(state)
    epf = epf_scenes(args, packets, source_k)
    for name in ('inceventgs', 'epf', 'epf_zero'):
        if name == 'inceventgs':
            cloud, options = inc, inc_options
            prediction = state['camera_to_world'][source_ids].double().numpy()
            seconds = state['optimization_seconds']
        else:
            _, cloud, options, prediction, seconds = next(epf)
        if name != 'epf_zero':
            scale, rotation, translation, errors = similarity(prediction, reference)
        query = query_in_method_frame(queries, rotation, translation, scale)
        rendered = render(cloud, options, query, intrinsics, width, height)
        scores, summary, brightness, corrected = score_views(rendered, target, perceptual)
        metrics[name] = dict(seconds=seconds, ate_m=None if name == 'epf_zero' else float(np.sqrt(np.mean(errors**2))),
                             scores=summary, query_alignment='epf' if name == 'epf_zero' else name,
                             brightness=brightness, source_poses=prediction.tolist(), sim3_scale=scale,
                             sim3_rotation=rotation.tolist(), sim3_translation=translation.tolist())
        for row, views, pose in zip(rows, scores, query, strict=True):
            row['scores'][name] = dict(views, query_in_model_frame=pose.tolist())
        raw[name] = rendered.cpu().numpy()
        panels.extend((rendered, corrected))

    montage = torch.cat([torch.cat([panel[i] for panel in panels], dim=1) for i in range(len(rows))])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output.with_suffix('.png')), montage.mul(255).round().byte().cpu().numpy()):
        raise OSError('Unable to write the TUM-VIE paired render')
    payload = args.output.with_suffix('.npz')
    np.savez_compressed(payload, **raw)
    report = dict(protocol_sha256=hash_file(args.protocol), fit_audit_sha256=hash_file(audit_path),
                  inc_weights_sha256=hash_file(state_path), epf_weights_sha256=hash_file(args.epf_weights),
                  render_sha256=hash_file(payload), event_counts=[row['events'] for row in fit['packets']],
                  source_poses=reference.tolist(), metrics=metrics, results=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'epf-smoke', 'score'))
    for name in ('root', 'prepared', 'protocol', 'workspace', 'trajectory', 'assets', 'epf_weights', 'output'):
        parser.add_argument(name, type=Path)
    evaluate(parser.parse_args())
