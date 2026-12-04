"""Lock visual targets and poses for a future common-camera TUM-VIE comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tarfile import open as open_tar

import cv2
import h5py
import numpy as np
import yaml

from dsec_data import camera_matrix, indexed_lower_bound, resize_intrinsics
from evaluate_tumvie_trajectory import extrinsic, reference_trajectory


SIZE = (640, 480)


def prepare(root, prepared, trajectory, upstream_config, sequence='mocap-desk2'):
    intrinsics_path = root / 'camera-calibrationA.json'
    marker_path = root / 'mocap-imu-calibrationA.json'
    calibration_bytes = intrinsics_path.read_bytes()
    marker_bytes = marker_path.read_bytes()
    calib = json.loads(calibration_bytes)['value0']
    marker = json.loads(marker_bytes)['value0']
    track_raw = trajectory.read_bytes()
    track = json.loads(track_raw)
    upstream_bytes = upstream_config.read_bytes()
    data = yaml.safe_load(upstream_bytes)['data']
    start, stop = data['training_start_index'], data['training_end_index']
    if (data['scene'] != sequence or stop - start != 40 or data['interval_selection'] != 1
            or data['upsample_ts_factor'] != 1 or track['sequence'] != sequence
            or track['frames'] != list(range(start, stop))):
        raise ValueError('Expected the published contiguous 40-frame trajectory for the selected scene')
    fit = list(range(start, start + 28))
    targets = list(range(start + 30, stop, 3))
    intrinsics = calib['intrinsics'][0]['intrinsics']
    native_k = camera_matrix([intrinsics[key] for key in ('fx', 'fy', 'cx', 'cy')])
    distortion = np.array([intrinsics[f'k{idx}'] for idx in range(1, 5)])
    native_size = tuple(calib['resolution'][0])
    projection = resize_intrinsics(native_k, native_size, SIZE)
    raster_projection = projection.copy()
    raster_projection[:2, 2] += .5
    rectify = cv2.fisheye.initUndistortRectifyMap(native_k, distortion, np.eye(3), native_k,
                                               native_size, cv2.CV_32FC1)
    archive_path = root / sequence / f'{sequence}-vi_gt_data.tar.gz'
    frames = prepared / sequence / 'left_images_undistorted'
    target_files = [frames / f'{target:05d}.jpg' for target in targets]
    with open_tar(archive_path, 'r:gz') as archive:
        with archive.extractfile('left_images/image_timestamps_left.txt') as source:
            time_bytes = source.read()
        with archive.extractfile('mocap_data.txt') as source:
            mocap = np.loadtxt(source)
        prepared_time_bytes = (frames / 'image_timestamps_left.txt').read_bytes()
        if time_bytes != prepared_time_bytes:
            raise ValueError('Prepared target timestamps differ from the raw archive')
        times = np.loadtxt(frames / 'image_timestamps_left.txt')
        if not np.array_equal(times[track['frames']], track['timestamps_us']):
            raise ValueError('Tracked and visual timestamps disagree')
        imu_event = extrinsic(calib['T_imu_cam'][2])
        imu_visual = extrinsic(calib['T_imu_cam'][0])
        imu_marker = extrinsic(marker['T_imu_marker'])
        relative = np.linalg.solve(imu_event, imu_visual)
        event_reference = reference_trajectory(mocap, times[track['frames']], imu_marker, imu_event)
        visual_reference = reference_trajectory(mocap, times[targets], imu_marker, imu_visual)
        event_track = np.asarray(track['pose_reference'])
        target_rows = []
        for index, (frame, path) in enumerate(zip(targets, target_files, strict=True)):
            with archive.extractfile(f'left_images/{path.name}') as source:
                raw = source.read()
            gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            decoded = cv2.remap(gray, *rectify, cv2.INTER_LINEAR)
            success, jpg = cv2.imencode('.jpg', decoded, [cv2.IMWRITE_JPEG_QUALITY, 100])
            if not success or jpg.tobytes() != path.read_bytes():
                raise ValueError(f'Prepared grayscale cannot be reproduced at {frame}')
            target = cv2.resize(cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE), SIZE, interpolation=cv2.INTER_AREA)
            visual_c2w = event_reference[frame - fit[0]] @ relative
            pose_distance = float(np.max(np.abs(visual_c2w - visual_reference[index])))
            # Interpolating camera centres before or after the rigid rig offset
            # produces a small translation difference between mocap samples.
            if pose_distance > 1e-5:
                raise ValueError(f'Visual camera path disagrees with independent marker interpolation at {frame}: '
                                 f'{pose_distance:g}')
            target_rows.append(dict(frame=frame, timestamp_us=float(times[frame]),
                                    target_gray_u8_sha256=sha256(target.tobytes()).hexdigest(),
                                    raw_jpeg_sha256=sha256(raw).hexdigest(),
                                    visual_c2w_in_first_event=np.linalg.solve(event_reference[0], visual_c2w).tolist(),
                                    max_direct_marker_pose_difference=pose_distance))
    if np.max(np.abs(event_reference - event_track)) > 1e-7:
        raise ValueError('Stored or replayed reference event poses differ')
    delta_us = times[fit[1]] - times[fit[0]]
    event_start = int(np.ceil(times[fit[0]] - delta_us))
    event_end = int(np.ceil(times[fit[-1]] + delta_us))
    if event_end >= times[targets[0]]:
        raise ValueError('Padded event fit range overlaps the first target')
    event_file = root / sequence / f'{sequence}-events_left.h5'
    with h5py.File(event_file) as stream:
        event_time = stream['events/t']
        milliseconds = stream['ms_to_idx'][:]
        left, right = (indexed_lower_bound(event_time, milliseconds, value) for value in (event_start, event_end))
        if not (0 < left < right < len(event_time) and event_time[left - 1] < event_start <= event_time[left]
                and event_time[right - 1] < event_end <= event_time[right]):
            raise ValueError('Padded event interval cannot be verified')
        fit_events = dict(start_us=event_start, stop_us_exclusive=event_end, count=right-left,
                          first_index=left, stop_index_exclusive=right)
    return dict(sequence=sequence, calibration='A', fit_frames=fit, fit_event_bounds=fit_events,
                targets=target_rows,
                raw_calibration_sha256=sha256(calibration_bytes).hexdigest(),
                mocap_calibration_sha256=sha256(marker_bytes).hexdigest(),
                archived_trajectory_sha256=sha256(track_raw).hexdigest(),
                all_visual_timestamps_sha256=sha256(time_bytes).hexdigest(),
                published_inceventgs_config_sha256=sha256(upstream_bytes).hexdigest(),
                visual_projection=projection.tolist(), visual_raster_projection=raster_projection.tolist(),
                event_from_visual=relative.tolist(), target_size_wh=SIZE,
                opencv_version=cv2.__version__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'trajectory', 'upstream_config', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--sequence', choices=('mocap-desk', 'mocap-desk2'), default='mocap-desk2')
    args = parser.parse_args()
    report = prepare(args.root, args.prepared, args.trajectory, args.upstream_config, args.sequence)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
