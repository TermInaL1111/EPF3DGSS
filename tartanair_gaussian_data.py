"""TartanAir v2 monocular windows for the frozen Event-DVLT Gaussian head.

Only events, known source intrinsics and a frozen geometry checkpoint enter
map creation.  Target RGB/depth/pose are supervision labels passed to the
renderer and the geometry audit; they are not conditions of the Gaussian map.

Verified on-disk format (RetroOffice/P000, checked 2026-12-15):

* RGB and depth are 640x640 PNGs at 10 Hz.  Depth is an RGBA packing of a
  little-endian float32 metric depth in metres: R + G<<8 + B<<16 + A<<24.
* ``events_lcam_front.h5`` stores ``events/{x,y,t,p}`` with t int64 ns and p
  uint8, plus ``ms_to_idx``.  Reading requires ``hdf5plugin``.
* ``pose_lcam_front.txt`` rows are ``tx ty tz qx qy qz qw`` at 1 kHz.  The
  quaternion is camera-to-world in NED *camera* axes (x forward, y right, z
  down).  The image/depth camera uses the usual optical axes (x right, y down,
  z forward), so the rendered pose is ``R_quat @ CAMERA_AXIS_FIX`` (verified by
  depth reprojection and independent PnP to 0.02 deg / 1 mm).
* Frame i is at i/10 s and pose row 100*i.  Events are aligned to that same
  clock (event sign vs. warped frame difference peaks at zero shift).

The established head expects a 640x480 event raster (RGB/depth are resized
from 640x640) and source intrinsics on the 224x168 grid.  Source frames are i
and i+4, the query/target frame is i+2 (interpolation, like the original
EventScape two-view protocol, but with the 504 head settings).  Each source
packet is causal: it ends at that source frame.
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401  registers the official TartanAir HDF5 filter
import numpy as np

from dsec_data import resize_intrinsics


NATIVE_HEIGHT = NATIVE_WIDTH = 640
MODEL_HEIGHT, MODEL_WIDTH = 480, 640
FRAME_NS = 100_000_000
POSE_ROW_STEP = 100

# Official TartanAir v2 monocular pinhole: 640x640, 90 degree FoV.
NATIVE_K = np.array([[320., 0., 320.],
                     [0., 320., 320.],
                     [0., 0., 1.]], dtype=np.float64)
# resize_intrinsics takes (width, height) shapes.
MODEL_K = resize_intrinsics(NATIVE_K, (NATIVE_WIDTH, NATIVE_HEIGHT),
                            (MODEL_WIDTH, MODEL_HEIGHT))
SOURCE_K = resize_intrinsics(NATIVE_K, (NATIVE_WIDTH, NATIVE_HEIGHT), (224, 168))
# Maps optical-frame points (x right, y down, z forward) into the NED camera
# axes used by the pose quaternion (x forward, y right, z down).
CAMERA_AXIS_FIX = np.array([[0., 0., 1.],
                            [1., 0., 0.],
                            [0., 1., 0.]], dtype=np.float64)

# New indoor scope: environment-level split, all available sequences.
TRAINING_ENVIRONMENTS = ('AbandonedFactory2', 'AmericanDiner', 'ArchVizTinyHouseDay',
                         'ArchVizTinyHouseNight', 'CoalMine', 'Hospital', 'House',
                         'Office', 'Restaurant', 'RetroOffice', 'Sewerage',
                         'Supermarket')
VALIDATION_ENVIRONMENTS = ('OldBrickHouseDay', 'OldBrickHouseNight', 'CountryHouse')
# Acquired but held out of the first training/validation round (dynamic scenes).
HELD_OUT_ENVIRONMENTS = ('CarWelding', 'CyberPunkDowntown')
SEQUENCE_PATTERN = re.compile(r'^P\d{3}$')

def quaternion_matrix(q):
    """Rotation matrix from an (x, y, z, w) quaternion."""
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = np.sqrt(x*x + y*y + z*z + w*w)
    if not np.isfinite(n) or n <= 0:
        raise ValueError('Invalid quaternion')
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]],
                    dtype=np.float64)


def pose_matrix(pose):
    """Optical-frame camera-to-world matrix from one 7-number TartanAir row."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Expected finite tx ty tz qx qy qz qw pose row')
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(pose[3:]) @ CAMERA_AXIS_FIX
    matrix[:3, 3] = pose[:3]
    return matrix


def decode_depth(path):
    """Decode TartanAir's RGBA-packed little-endian float32 metric depth."""
    packed = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if packed is None:
        raise FileNotFoundError(path)
    if packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[2] != 4:
        raise ValueError(f'Expected an RGBA uint8 depth PNG: {path}')
    raw = (packed[..., 0].astype(np.uint32)
           | (packed[..., 1].astype(np.uint32) << 8)
           | (packed[..., 2].astype(np.uint32) << 16)
           | (packed[..., 3].astype(np.uint32) << 24))
    depth = np.frombuffer(raw.astype('<u4').tobytes(), dtype='<f4').reshape(raw.shape)
    return depth.astype(np.float32)


def sequence_directory(root, environment, sequence):
    """Find one extracted sequence under a few compatible root layouts."""
    root = Path(root)
    candidates = (root / environment / 'Data_easy' / sequence,
                  root / environment / sequence,
                  root / 'Data_easy' / sequence,
                  root / sequence)
    required = ('events_lcam_front.h5', 'pose_lcam_front.txt',
                'image_lcam_front', 'depth_lcam_front')
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).exists() for name in required):
            return candidate
    tried = ', '.join(str(path) for path in candidates)
    raise FileNotFoundError(f'No extracted TartanAir sequence {environment}/{sequence}; tried {tried}')


def _png_indices(directory, pattern):
    indices = {}
    for path in sorted(Path(directory).glob(pattern)):
        prefix = path.name.split('_')[0]
        if not prefix.isdigit():
            raise ValueError(f'Unexpected TartanAir frame filename {path}')
        index = int(prefix)
        if index in indices:
            raise ValueError(f'Duplicate TartanAir frame index {index} in {directory}')
        indices[index] = path
    return indices


def present_sequences(root, environment):
    """Pxxx sequences whose extracted directory exists, sorted by index."""
    root = Path(root)
    bases = (root / environment / 'Data_easy', root / environment,
             root / 'Data_easy', root)
    found = set()
    for base in bases:
        if not base.is_dir():
            continue
        for path in base.iterdir():
            if path.is_dir() and SEQUENCE_PATTERN.fullmatch(path.name):
                found.add(path.name)
        if found:
            break
    sequences = []
    for sequence in sorted(found):
        try:
            sequence_directory(root, environment, sequence)
        except FileNotFoundError:
            continue
        sequences.append(sequence)
    return sequences


def default_sequence_split(root):
    """Environment-level split using every available sequence.

    All available sequences of the 12 training environments train; all
    available sequences of the 3 validation environments validate.  Acquisitions
    held out of the first round (CarWelding, CyberPunkDowntown) and evaluation
    datasets are never included.
    """
    train = {environment: present_sequences(root, environment)
             for environment in TRAINING_ENVIRONMENTS}
    val = {environment: present_sequences(root, environment)
           for environment in VALIDATION_ENVIRONMENTS}
    return {'train': train, 'val': val}


def required_environments(root, environments=None):
    """Required environments that currently have no reader-ready sequence."""
    if environments is None:
        environments = TRAINING_ENVIRONMENTS + VALIDATION_ENVIRONMENTS
    return [environment for environment in environments
            if not present_sequences(root, environment)]


class TartanAirGaussianSequence:
    """Two causal event packets (sources i/i+4) with target frame i+2 at 10 Hz."""

    def __init__(self, root, environment, sequence, packet_us=20000, target_offset=2,
                 source_offsets=(0, 4)):
        if target_offset != 2 or tuple(source_offsets) != (0, 4):
            raise ValueError('The TartanAir head path uses sources i/i+4 and target i+2')
        if int(packet_us) <= 0:
            raise ValueError('Event packet length must be positive')
        self.root = Path(root)
        self.environment = environment
        self.sequence_name = sequence
        self.name = f'{environment}/{sequence}'
        self.sequence = self
        self.directory = sequence_directory(root, environment, sequence)
        self.packet_us = int(packet_us)
        self.source_offsets = (0, 4)
        self.target_offset = 2
        self.render_k = MODEL_K.copy()
        self.source_k = SOURCE_K.copy()

        self.image_paths = _png_indices(self.directory / 'image_lcam_front', '*_lcam_front.png')
        self.depth_paths = _png_indices(self.directory / 'depth_lcam_front',
                                        '*_lcam_front_depth.png')
        if not self.image_paths or set(self.image_paths) != set(self.depth_paths):
            raise ValueError(f'Image/depth frame sets disagree in {self.name}')
        count = len(self.image_paths)
        if set(self.image_paths) != set(range(count)):
            raise ValueError(f'Non-contiguous image indices in {self.name}')
        self.frame_count = count
        self.frames = list(range(count))

        poses = np.loadtxt(self.directory / 'pose_lcam_front.txt', dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
            raise ValueError(f'Invalid pose rows in {self.name}')
        self.poses = poses
        self.pose_rows = len(poses)

        self._h5 = h5py.File(self.directory / 'events_lcam_front.h5', 'r')
        if 'events' not in self._h5 or 'ms_to_idx' not in self._h5:
            self.close()
            raise ValueError(f'Missing events or ms_to_idx in {self.name}')
        self._events = self._h5['events']
        for key in ('x', 'y', 't', 'p'):
            if key not in self._events:
                self.close()
                raise ValueError(f'Missing events/{key} in {self.name}')
        self._t = self._events['t']
        self._x = self._events['x']
        self._y = self._events['y']
        self._p = self._events['p']
        self.event_count = len(self._t)
        if self.event_count < 2:
            self.close()
            raise ValueError(f'No events in {self.name}')
        self.t_min = int(self._t[0])
        self.t_max = int(self._t[-1])
        if self.t_min < 0 or self.t_max <= self.t_min:
            self.close()
            raise ValueError(f'Invalid event time range in {self.name}')
        self._ms = self._h5['ms_to_idx'][:].astype(np.int64)
        self._ms_valid = self._validate_ms_index()

        # A source packet needs events for the complete [frame-packet, frame]
        # interval, exactly like the DSEC window-bound check.
        packet_ns = self.packet_us * 1000
        pose_frame_max = (self.pose_rows - 1) // POSE_ROW_STEP
        event_frame_min = (self.t_min + packet_ns + FRAME_NS - 1) // FRAME_NS
        event_frame_max = self.t_max // FRAME_NS
        source_min = max(0, event_frame_min)
        source_max = min(self.frame_count - 1, pose_frame_max, event_frame_max)
        # Windows need source i, source i+4 and target i+2 in valid frames.
        first = source_min
        last = source_max - self.source_offsets[1]
        self.indices = list(range(first, last + 1)) if last >= first else []
        if not self.indices:
            self.close()
            raise ValueError(f'No usable TartanAir source windows in {self.name}')

    @property
    def ms_index_valid(self):
        return self._ms_valid

    def _validate_ms_index(self):
        """Only a coarse index guard; exact bounds are verified per lookup.

        TartanAir's ``ms_to_idx`` occasionally points one millisecond late (in
        P000 every 100 ms, at the frame boundaries), so it is used to bracket
        and the bracket is checked against the timestamps before searching.
        """
        ms = self._ms
        if len(ms) < 2 or int(ms[0]) != 0 or np.any(np.diff(ms) < 0):
            return False
        if self.t_min >= 1_000_000_000 or int(ms[-1]) > self.event_count:
            return False
        return True

    def close(self):
        handle = getattr(self, '_h5', None)
        if handle is not None:
            handle.close()
            self._h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _binary_lower_bound(self, value_ns):
        lo, hi = 0, self.event_count
        while lo < hi:
            mid = (lo + hi) // 2
            if int(self._t[mid]) < value_ns:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _lower_bound(self, value_ns):
        if value_ns <= self.t_min:
            return 0
        if value_ns > self.t_max:
            return self.event_count
        if not self._ms_valid:
            return self._binary_lower_bound(value_ns)
        bucket = int(value_ns // 1_000_000)
        # The stored index can lag by a millisecond at frame boundaries, so use
        # a small bracket and verify its endpoints against the real timestamps.
        low = max(bucket - 4, 0)
        high = min(bucket + 4, len(self._ms) - 1)
        lo = int(self._ms[low])
        hi = int(self._ms[high])
        if high == len(self._ms) - 1:
            hi = self.event_count
        if not (0 <= lo <= hi <= self.event_count):
            raise ValueError(f'Invalid ms_to_idx bounds in {self.name}')
        if (lo > 0 and int(self._t[lo - 1]) >= value_ns) or (hi < self.event_count and int(self._t[hi]) < value_ns):
            return self._binary_lower_bound(value_ns)
        timestamps = self._t[lo:hi]
        return lo + int(np.searchsorted(timestamps, value_ns, side='left'))

    def _event_slice(self, start_ns, end_ns):
        lo = self._lower_bound(int(start_ns))
        hi = self._lower_bound(int(end_ns))
        if hi < lo:
            raise ValueError(f'Inverted event range in {self.name}')
        x = self._x[lo:hi].astype(np.float64)
        y = self._y[lo:hi].astype(np.float64) * (MODEL_HEIGHT / NATIVE_HEIGHT)
        t = self._t[lo:hi].astype(np.int64)
        p = self._p[lo:hi].astype(np.float64)
        return x, y, t, p

    def packet(self, view, index):
        """Causal event packet ending at source frame index+source_offsets[view]."""
        frame = index + self.source_offsets[view]
        end_ns = frame * FRAME_NS
        x, y, t, p = self._event_slice(end_ns - self.packet_us * 1000, end_ns)
        return np.stack((x, y, (t - end_ns).astype(np.float64) / 1000.0, p))

    def packet_event_count(self, view, index):
        frame = index + self.source_offsets[view]
        end_ns = frame * FRAME_NS
        return (self._lower_bound(end_ns) - self._lower_bound(end_ns - self.packet_us * 1000))

    def source_interval(self, first, last):
        """Events in [frame first, frame last), timestamps absolute microseconds."""
        start_ns, end_ns = first * FRAME_NS, last * FRAME_NS
        x, y, t, p = self._event_slice(start_ns, end_ns)
        return (np.stack((x, y, t.astype(np.float64) / 1000.0, p)),
                np.array([start_ns / 1000.0, end_ns / 1000.0], dtype=np.float64))

    def _image_bgr(self, frame):
        frame = int(frame)
        path = self.image_paths.get(frame)
        if path is None:
            raise FileNotFoundError(f'Missing image frame {frame} in {self.name}')
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {path}')
        if image.shape[:2] != (NATIVE_HEIGHT, NATIVE_WIDTH):
            raise ValueError(f'Unexpected TartanAir image shape {image.shape} in {self.name}')
        return cv2.resize(image, (MODEL_WIDTH, MODEL_HEIGHT), interpolation=cv2.INTER_AREA)

    def gray(self, frame):
        return cv2.cvtColor(self._image_bgr(frame), cv2.COLOR_BGR2GRAY)

    def native_gray(self, frame):
        return cv2.cvtColor(self._image_bgr(frame), cv2.COLOR_BGR2GRAY)

    def source_rgb(self, index):
        images = []
        for offset in self.source_offsets:
            bgr = self._image_bgr(index + offset)
            images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.stack(images)

    def depth(self, frame):
        path = self.depth_paths.get(int(frame))
        if path is None:
            raise FileNotFoundError(f'Missing depth frame {frame} in {self.name}')
        depth = decode_depth(path)
        if depth.shape != (NATIVE_HEIGHT, NATIVE_WIDTH):
            raise ValueError(f'Unexpected TartanAir depth shape {depth.shape} in {self.name}')
        depth = cv2.resize(depth, (MODEL_WIDTH, MODEL_HEIGHT), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth >= .1) & (depth <= 200.)
        return np.where(valid, depth, 0.).astype(np.float32)

    def pose_world(self, frame):
        row = POSE_ROW_STEP * int(frame)
        if row >= self.pose_rows:
            raise ValueError(f'Missing pose row {row} for frame {frame} in {self.name}')
        return pose_matrix(self.poses[row])

    def _relative_poses(self, index):
        first = self.pose_world(index + self.source_offsets[0])
        second = self.pose_world(index + self.source_offsets[1])
        return np.stack((np.eye(4), np.linalg.inv(first) @ second))

    def supervision(self, index):
        depths = np.stack([self.depth(index + offset) for offset in self.source_offsets])
        source_k = np.stack([self.source_k] * 2)
        poses = self._relative_poses(index)
        first = self.pose_world(index + self.source_offsets[0])
        target = self.pose_world(index + self.target_offset)
        query = np.linalg.inv(first) @ target
        gray = self.gray(index + self.target_offset)
        return depths, source_k, poses, query, self.render_k, gray

    def source_supervision(self, index):
        poses = self._relative_poses(index)
        gray = np.stack([self.gray(index + offset) for offset in self.source_offsets])
        return poses, self.render_k, gray

    def event_gray_supervision(self, index, depth):
        del depth  # events and RGB share one camera in TartanAir
        gray = np.stack([self.gray(index + offset) for offset in self.source_offsets])
        return gray.astype(np.float32) / 255., np.ones_like(gray, dtype=bool)

    def event_observation(self, index):
        raise NotImplementedError('Native-pixel event supervision is DSEC/MVSEC-specific')

    def window(self, index):
        sources = [index + offset for offset in self.source_offsets]
        return dict(index=index, sources=sources, target=index + self.target_offset,
                    source_time_ns=[frame * FRAME_NS for frame in sources],
                    target_time_ns=(index + self.target_offset) * FRAME_NS)


def open_tartanair_sequences(root, splits, packet_us=20000, stack=None):
    """Instantiate readers for a {split: {environment: [sequences]}} mapping."""
    data = {}
    for split, environments in splits.items():
        for environment, sequences in environments.items():
            for sequence in sequences:
                name = f'{environment}/{sequence}'
                if name in data:
                    raise ValueError(f'Duplicate TartanAir sequence {name}')
                reader = TartanAirGaussianSequence(root, environment, sequence, packet_us=packet_us)
                data[name] = reader
                if stack is not None:
                    stack.callback(reader.close)
    return data


def _audit_sequence(reader, interval):
    counts = [reader.packet_event_count(view, index)
              for index in reader.indices for view in (0, 1)]
    duration = (reader.t_max - reader.t_min) / 1e9
    return dict(
        name=reader.name,
        packet_us=reader.packet_us,
        frames=reader.frame_count,
        pose_rows=reader.pose_rows,
        events=reader.event_count,
        event_seconds=[reader.t_min / 1e9, reader.t_max / 1e9],
        event_rate_hz=reader.event_count / duration,
        ms_index_valid=bool(reader.ms_index_valid),
        windows=len(reader.indices),
        window_range=[reader.indices[0], reader.indices[-1]],
        source_offsets=list(reader.source_offsets),
        target_offset=reader.target_offset,
        median_source_packet_events=float(np.median(counts)),
        max_source_packet_events=int(max(counts)),
        interval_events=interval,
    )


def main(args):
    if args.command == 'check':
        report = dict(root=str(args.root), packet_us=args.packet_us,
                      training_environments=list(TRAINING_ENVIRONMENTS),
                      validation_environments=list(VALIDATION_ENVIRONMENTS),
                      held_out_environments=list(HELD_OUT_ENVIRONMENTS),
                      available={environment: present_sequences(args.root, environment)
                                 for environment in TRAINING_ENVIRONMENTS
                                 + VALIDATION_ENVIRONMENTS + HELD_OUT_ENVIRONMENTS},
                      missing_required=required_environments(args.root),
                      splits=default_sequence_split(args.root))
        if args.environment and args.sequence:
            with TartanAirGaussianSequence(args.root, args.environment, args.sequence,
                                           packet_us=args.packet_us) as reader:
                report['audit'] = _audit_sequence(reader, args.interval_seconds)
        text = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(text)
        print(text, end='')
    else:
        raise ValueError(args.command)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check',))
    parser.add_argument('root', type=Path)
    parser.add_argument('--packet-us', type=int, default=20000)
    parser.add_argument('--environment')
    parser.add_argument('--sequence')
    parser.add_argument('--interval-seconds', type=int, default=1)
    parser.add_argument('--out', type=Path)
    main(parser.parse_args())
