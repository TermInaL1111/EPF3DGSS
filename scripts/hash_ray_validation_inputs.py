"""Hash decoded left-event packets, camera arrays and grayscale targets on the fixed validation windows."""

from collections import defaultdict
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from audit_nvs_504 import ROOT, digest, read
from audit_ray_resolution import WIDE_MANIFEST, short_queries
from audit_ray_heads import WORK
from dsec_data import DSECSequence, camera_matrix, rectified_transform, resize_intrinsics
from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence, load_dsec_camera_splits
from eventscape_gaussian_data import load_camera_splits, open_gaussian_sequences


def array_sha(value, dtype):
    return sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def event_packet(packet):
    assert packet.shape[0] == 4 and np.isfinite(packet).all()
    return {'count': packet.shape[1], 'sha256': array_sha(packet, '<f8')}


def source_k_hashes(calibration, native_wh):
    sizes = ((224, 168), (504, 378))
    ray_uv = np.array([[.1, .15], [.5, .5], [.9, .85]])
    rays, hashes = [], {}
    for wh in sizes:
        k = np.stack([resize_intrinsics(matrix, native_wh, wh) for matrix in calibration])
        rays.append((ray_uv * wh - .5 - k[:, None, :2, 2]) /
                    np.diagonal(k, axis1=1, axis2=2)[:, None, :2])
        hashes[str(wh[0])] = array_sha(k, '<f4')
    np.testing.assert_allclose(rays[0], rays[1], atol=1e-6, rtol=0)
    return hashes


def short_windows(config):
    dsec_root = Path(config['root'])
    dsec = load_dsec_camera_splits(Path(config['dsec_temporal_cameras']))['val']
    eventscape = load_camera_splits(Path(config['eventscape_cameras']))['val']
    _, keys = short_queries(ROOT / 'visibility_train', 'val_012000.json', 144)
    grouped = defaultdict(list)
    for name, sources, target in keys:
        grouped[name].append((sources, target))
    rows = []
    with ExitStack() as stack:
        sequences = open_gaussian_sequences(Path(config['eventscape_root']), {'val': eventscape}, stack,
                                            target_offset=4)
        for name, group in grouped.items():
            sequence = sequences.get(name)
            if sequence is None:
                sequence = stack.enter_context(closing(
                    DSECTemporalGaussianSequence(dsec_root, name, dsec[name], target_offset=4)))
            for sources, target in group:
                frame = sources[0]
                assert frame in sequence.indices
                assert tuple(frame + offset for offset in sequence.source_offsets) == sources
                assert frame + sequence.target_offset == target
                _, source_k, poses, query, query_k, gray = sequence.supervision(frame)
                rows.append(dict(sequence=name, sources=sources, target=target,
                                 events=[event_packet(sequence.packet(view, frame)) for view in (0, 1)],
                                 source_k_sha256=source_k_hashes(source_k, (224, 168)),
                                 source_reference_poses_sha256=array_sha(poses, '<f4'),
                                 query_c2w_sha256=array_sha(query, '<f4'), query_k_sha256=array_sha(query_k, '<f4'),
                                 target_gray_sha256=array_sha(gray, 'u1')))
    return rows


def wide_windows(config):
    roster = read(WIDE_MANIFEST)
    rows = []
    for name, sequence in roster['sequences'].items():
        if not sequence['used_as_validation']:
            continue
        with closing(DSECSequence(Path(config['root']), name, window_us=roster['event_window_us'],
                                  monocular=True)) as source:
            intrinsics = source.calib['intrinsics']
            source_k = camera_matrix(intrinsics['camRect0']['camera_matrix'])
            rgb = intrinsics['camRect1']
            query_k = resize_intrinsics(camera_matrix(rgb['camera_matrix']), rgb['resolution'], (640, 480))
            event_from_rgb = np.linalg.inv(rectified_transform(source.calib, 1, 0))
            offsets = roster['source_offsets']
            for window in sequence['windows']:
                indices = window['frames']
                sources = [indices[offset] for offset in offsets]
                events = [event_packet(source.packet(0, frame)) for frame in sources]
                queries = []
                for offset in roster['target_offsets']:
                    frame = indices[offset]
                    path = source.root / f'images/left/rectified/{frame:06}.png'
                    target = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (640, 480),
                                        interpolation=cv2.INTER_AREA)
                    queries.append(dict(frame=frame, offset=offset, gray_sha256=array_sha(target, 'u1')))
                rows.append(dict(sequence=name, sources=sources, events=events, queries=queries,
                                 source_k_sha256=source_k_hashes(source_k[None], (640, 480)),
                                 source_reference_poses_sha256=array_sha(
                                     np.asarray(window['event_c2w'])[offsets], '<f8'),
                                 rgb_c2w_sha256=array_sha(window['rgb_c2w'], '<f8'),
                                 rgb_k_sha256=array_sha(query_k, '<f8'),
                                 event_from_rgb_sha256=array_sha(event_from_rgb, '<f8')))
    return rows


if __name__ == '__main__':
    cv2.setNumThreads(1)
    config = read(WORK / 'control_train/config.json')
    short, wide = short_windows(config), wide_windows(config)
    assert len(short) == 144 and sum(len(row['queries']) for row in wide) == 72
    print(json.dumps(dict(wide_manifest_sha256=digest(WIDE_MANIFEST), raster_wh=[640, 480],
                          event_encoding='x, y, t, polarity in row-major little-endian float64',
                          short=short, wide=wide), indent=2, allow_nan=False))
