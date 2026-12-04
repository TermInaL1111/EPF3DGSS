"""Replay the five archived EPF trajectories against the released calibration and mocap."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from evaluate_tumvie_trajectory import extrinsic, reference_trajectory
from review_inceventgs_archive import sim3_errors


CALIBRATIONS = {'mocap-1d-trans': 'B', 'mocap-3d-trans': 'B', 'mocap-6dof': 'B',
                'mocap-desk': 'A', 'mocap-desk2': 'A'}


def relative(prediction, truth, scale, lag):
    predicted = np.linalg.solve(prediction[:-lag], prediction[lag:])
    reference = np.linalg.solve(truth[:-lag], truth[lag:])
    rotation = predicted[:, :3, :3].transpose(0, 2, 1) @ reference[:, :3, :3]
    degrees = np.rad2deg(Rotation.from_matrix(rotation).magnitude())
    displacement = np.linalg.norm(predicted[:, :3, 3] * scale - reference[:, :3, 3], axis=1)
    return dict(edges=len(degrees), rotation_mean_deg=float(degrees.mean()),
                translation_rmse_m=float(np.sqrt(np.mean(displacement**2))),
                rotation_deg=degrees.tolist(), translation_m=displacement.tolist())


def audit(records, root, configs, checkpoint, historical):
    weights = sha256(checkpoint.read_bytes()).hexdigest()
    historical_scenes = json.loads(historical.read_text())['scenes']
    scenes = {}
    for name, version in CALIBRATIONS.items():
        candidate = (records / f'{name}.json').read_bytes()
        row = json.loads(candidate)
        config = (configs / f'{name}.yaml').read_bytes()
        data = yaml.safe_load(config)['data']
        frames = list(range(data['training_start_index'], data['training_end_index']))
        if (data['scene'] != name or data['interval_selection'] != 1 or data['upsample_ts_factor'] != 1
                or row['sequence'] != name or row['frames'] != frames or len(frames) != 40
                or row['geometry_checkpoint_sha256'] != weights or row['event_camera'] != 'left'):
            raise ValueError(f'{name}: the camera, checkpoint or official frame cohort changed')
        camera = (root / f'camera-calibration{version}.json').read_bytes()
        marker = (root / f'mocap-imu-calibration{version}.json').read_bytes()
        with open_tar(root / name / f'{name}-vi_gt_data.tar.gz') as archive:
            with archive.extractfile('left_images/image_timestamps_left.txt') as stream:
                timestamp_bytes = stream.read()
            with archive.extractfile('mocap_data.txt') as stream:
                mocap_bytes = stream.read()
        times = np.loadtxt(BytesIO(timestamp_bytes))[frames]
        truth = reference_trajectory(np.loadtxt(BytesIO(mocap_bytes)), times,
                                     extrinsic(json.loads(marker)['value0']['T_imu_marker']),
                                     extrinsic(json.loads(camera)['value0']['T_imu_cam'][2]))
        prediction = np.asarray(row['pose_prediction'])
        if (not np.array_equal(times, row['timestamps_us']) or prediction.shape != truth.shape
                or not np.array_equal(truth, row['pose_reference']) or not np.isfinite(prediction).all()):
            raise ValueError(f'{name}: raw timestamps or the motion-capture trajectory changed')
        errors, scale = sim3_errors(prediction[:, :3, 3], truth[:, :3, 3])
        ate = float(np.sqrt(np.mean(errors**2)))
        if (abs(ate - row['ate_m']) > 1e-9 or abs(scale - row['fit_scale']) > 1e-9
                or not np.allclose(errors, row['errors_m'], rtol=0, atol=1e-9)):
            raise ValueError(f'{name}: recomputed absolute trajectory error differs')
        record = dict(frames=frames, calibration=version, ate_m=ate, errors_m=errors.tolist(),
                      scale=scale, relative={str(lag): relative(prediction, truth, scale, lag) for lag in (1, 4)},
                      sha256={key: sha256(value).hexdigest() for key, value in dict(
                          record=candidate, config=config, camera=camera, marker=marker,
                          timestamps=timestamp_bytes, mocap=mocap_bytes).items()})
        if name in historical_scenes:
            historical_row = historical_scenes[name]
            suffix, _ = sim3_errors(prediction[1:, :3, 3], truth[1:, :3, 3])
            suffix_ate = float(np.sqrt(np.mean(suffix**2)))
            if (historical_row['frames'] != frames[1:] or abs(suffix_ate - historical_row['epf_ate_m']) > 1e-9
                    or not np.allclose(suffix, historical_row['epf_errors_m'], rtol=0, atol=1e-9)):
                raise ValueError(f'{name}: same-frame historical EPF suffix differs')
            record['historical_suffix'] = dict(queries=len(suffix), epf_ate_m=suffix_ate,
                                                inceventgs_ate_m=historical_row['inceventgs_ate_m'])
        scenes[name] = record
    return dict(event_camera='left', checkpoint_sha256=weights, historical_sha256=sha256(historical.read_bytes()).hexdigest(),
                scoring='Single Sim(3) per trajectory; relative translation uses the same fitted scale', scenes=scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('records', 'root', 'configs', 'checkpoint', 'historical', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = audit(args.records, args.root, args.configs, args.checkpoint, args.historical)
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as stream:
        stream.write(payload)
