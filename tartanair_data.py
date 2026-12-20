"""TartanAir V2 Data_easy RGB / event / depth reader for Event-DVLT training.

Data layout (for one environment)::

    <root>/<env>/Data_easy/{image,depth,events}_lcam_front.zip

Each archive is immutable once ``<zip>.verified.json`` exists; this module never
opens, and never extracts from, a ``.part`` file or an archive without that
proof file.  Members are copied atomically into a shared extraction cache::

    <cache>/<env>/Data_easy/Pxxx/{image_lcam_front,depth_lcam_front,...}

TartanAir conventions audited on 2026-12-15 (see audit_tartanair.py and
md/nextplan/1215_indoor_protocol/tartanair_audit.md):

* RGB and depth are 640 x 640.  Depth is an RGBA PNG carrying a little-endian
  float32 (R + G<<8 + B<<16 + A<<24), in metres.
* Events are in a 640 x 640 raster with ESIM polarity (p=1 positive).
* The 1 kHz pose file in the events ZIP is camera-to-world, metres, quaternion
  order (qx, qy, qz, qw).  Row 100*i equals 10 Hz image pose row i.  The camera
  frame is the AirSim body frame: x forward, y right, z down, with depth along
  camera x.  World axes are NED-like (z down).  Pose is not needed by the
  geometry-distillation objective; it is used only by the audit.
* Official intrinsics at 640 x 640 are fx=fy=320, cx=cy=320 (90 degree FoV).
  Pixel u maps camera y and pixel v maps camera z.  For the event raster the
  image is resized 640 x 640 -> 640 x 480; event coordinates use origin
  scaling (u' = u, v' = 0.75*v), so K becomes
  [[320,0,320],[0,240,240],[0,0,1]].
* Image frame i has timestamp i*0.1 s.  Events are strictly causal: the packet
  is [t_frame - window, t_frame), with t_frame = i*100 ms, and is returned with
  t in microseconds relative to the frame (all t < 0).  Frame 0 has no causal
  events and is not a valid source end.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2
import h5py
import hdf5plugin  # registers the Blosc filter 32001 used by TartanAir events
import numpy as np

CACHE_ROOT = Path(os.environ.get('TARTANAIR_CACHE', '/data/userwj/datasets/TartanAirV2_extracted'))

TRAIN_ENVIRONMENTS = (
    'AbandonedFactory2', 'AmericanDiner', 'ArchVizTinyHouseDay',
    'ArchVizTinyHouseNight', 'CoalMine', 'Hospital', 'House', 'Office',
    'Restaurant', 'RetroOffice', 'Sewerage', 'Supermarket',
)
DEV_ENVIRONMENTS = ('OldBrickHouseDay', 'OldBrickHouseNight', 'CountryHouse')
DYNAMIC_ENVIRONMENTS = ('CarWelding', 'CyberPunkDowntown')
REQUIRED_ENVIRONMENTS = TRAIN_ENVIRONMENTS + DEV_ENVIRONMENTS

MODALITIES = ('image', 'depth', 'events')
ARCHIVE_NAME = '{modality}_lcam_front.zip'

NATIVE_WIDTH = NATIVE_HEIGHT = 640
EVENT_WIDTH, EVENT_HEIGHT = 640, 480
RGB_WIDTH, RGB_HEIGHT = 224, 168
RGB_SIZE_504 = (378, 504)   # native DVLT indoor geometry grid; uniform 0.7875x of 640x480
POSE_PERIOD_NS = 100_000_000  # native 10 Hz RGB timestamp
EVENT_WINDOW_MS = 20.0        # fixed causal window (DSEC uses a 20 ms packet)
MIN_EVENTS = 1000             # do not keep an essentially empty causal packet

# Official pinhole intrinsics, before any resampling.
K_NATIVE = np.array([[320., 0., 320.],
                     [0., 320., 320.],
                     [0., 0., 1.]], dtype=np.float64)
# 640x640 -> 640x480 event raster: u'=u, v'=0.75 v (origin scaling).
K_EVENT = np.array([[320., 0., 320.],
                    [0., 240., 240.],
                    [0., 0., 1.]], dtype=np.float64)
# The 224x168 RGB view is a uniform 0.35 scale of the 640x480 raster.
K_RGB = K_EVENT * 0.35
K_RGB[2, 2] = 1.


def _archive(root, env, modality):
    return Path(root) / env / 'Data_easy' / ARCHIVE_NAME.format(modality=modality)


def _proof(path):
    return path.with_name(path.name + '.verified.json')


def verified_archive(root, env, modality):
    """Return a verified archive path and its proof payload, or raise."""
    path = _archive(root, env, modality)
    proof = _proof(path)
    if not path.is_file() or not proof.is_file():
        raise FileNotFoundError(
            f'TartanAir archive is not verified: {path} '
            f'(need the .zip and .zip.verified.json; .part files are never read)')
    info = json.loads(proof.read_text())
    if not info.get('crc_ok'):
        raise ValueError(f'Archive proof records a failed CRC check: {proof}')
    if info.get('bytes') is not None and int(info['bytes']) != path.stat().st_size:
        raise ValueError(f'Archive size does not match proof: {path}')
    return path, info


def archive_hashes(root, env):
    """SHA-256 (from the acquisition proof), size, and entry count per modality."""
    out = {}
    for modality in MODALITIES:
        path, info = verified_archive(root, env, modality)
        out[modality] = {
            'path': str(path),
            'bytes': int(info['bytes']),
            'sha256': info['sha256'],
            'md5': info.get('md5'),
            'zip_entries': info.get('zip_entries'),
            'verified_utc': info.get('verified_utc'),
        }
    return out


def _destination(cache_root, modality, name):
    """Map an archive member to its cache path.

    Image and depth ZIPs carry the 10 Hz per-frame pose, while the events ZIP
    carries the 1 kHz trajectory under the same member name.  Keep the two
    distinct in the shared cache instead of letting one overwrite the other.
    """
    dest = Path(cache_root) / name
    if modality in ('image', 'depth') and dest.name == 'pose_lcam_front.txt':
        dest = dest.with_name('pose_lcam_front_10hz.txt')
    return dest


def _extract_one(archive, info, dest):
    """Extract one member to a unique sibling temp file, then atomically replace."""
    if dest.is_file() and dest.stat().st_size == info.file_size:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(f'{dest.name}.partial.{os.getpid()}')
    try:
        with archive.open(info) as source, temporary.open('wb') as target:
            shutil.copyfileobj(source, target, 8 * 1024 ** 2)
        if temporary.stat().st_size != info.file_size:
            raise IOError(f'Short extraction for {info.filename}')
        os.replace(temporary, dest)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def extract_archive(root, env, modality, cache_root=CACHE_ROOT, parts=None):
    """Extract verified archive members into the shared cache.

    One advisory lock per archive serialises writers.  Existing nonempty files
    of the expected size are reused, so interrupted extraction resumes.  Only
    the final verified ZIP is opened.
    """
    path, _ = verified_archive(root, env, modality)
    cache_root = Path(cache_root)
    target = cache_root / env / 'Data_easy'
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target / f'.{modality}.extract.lock'
    prefix = f'{env}/Data_easy/'
    written = skipped = 0
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with ZipFile(path) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    name = info.filename
                    if not name.startswith(prefix) or '..' in name.split('/'):
                        raise ValueError(f'Unexpected archive member: {name}')
                    if parts is not None:
                        # <env>/Data_easy/Pxxx/...
                        sequence = name[len(prefix):].split('/', 1)[0]
                        if sequence not in parts:
                            continue
                    dest = _destination(cache_root, modality, name)
                    if _extract_one(archive, info, dest):
                        written += 1
                    else:
                        skipped += 1
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return {'written': written, 'reused': skipped, 'cache': str(target)}


def ensure_sequence(root, env, part, cache_root=CACHE_ROOT):
    """Extract (if necessary) every member of one sequence from three archives."""
    for modality in MODALITIES:
        extract_archive(root, env, modality, cache_root, parts={part})
    return Path(cache_root) / env / 'Data_easy' / part


def parse_sequence(sequence):
    """Accept 'Env/P000' or 'Env/Data_easy/P000' and return (env, part)."""
    fields = Path(str(sequence)).parts
    if len(fields) == 3 and fields[1] == 'Data_easy':
        fields = (fields[0], fields[2])
    if len(fields) != 2:
        raise ValueError(f'Expected <environment>/Pxxx, got {sequence!r}')
    env, part = fields
    if not re.fullmatch(r'P\d{3}', part):
        raise ValueError(f'Expected a Pxxx sequence name, got {sequence!r}')
    return env, part


def normalize_protocol_split(train, val):
    """Validate and normalise the environment-level indoor protocol split.

    Training uses the twelve training environments (all available sequences by
    default); validation uses the three development environments.  Dynamic
    environments (CarWelding, CyberPunkDowntown) are acquired but held out of
    both roles.  There is no P000-P004/P005 rule: sequence ids are not used to
    partition an environment.
    """
    if not train or not val:
        raise ValueError('Both --train and --val need at least one sequence')

    def check(names, role, allowed):
        out = []
        for name in names:
            env, part = parse_sequence(name)
            if env in DYNAMIC_ENVIRONMENTS:
                raise ValueError(f'{env} is acquired but dynamically held out; '
                                 f'it cannot be used for {role}')
            if env not in allowed:
                raise ValueError(f'{env} cannot be used for {role}; expected one of '
                                 f'{", ".join(allowed)}')
            out.append(f'{env}/{part}')
        if len(set(out)) != len(out):
            raise ValueError(f'Duplicate sequences in {role}')
        return out

    train = check(train, 'training', TRAIN_ENVIRONMENTS)
    val = check(val, 'validation', DEV_ENVIRONMENTS)
    overlap = set(train) & set(val)
    if overlap:
        raise ValueError(f'Train/validation overlap: {sorted(overlap)}')
    return train, val


def sequence_inventory(root, env):
    """Check actual payloads in all three verified ZIPs, including both pose rates."""
    suffixes = {'events': '/events_lcam_front.h5', 'image': '_lcam_front.png',
                'depth': '_lcam_front_depth.png'}
    prefix = f'{env}/Data_easy/'
    inventory = {}
    for modality, suffix in suffixes.items():
        path, _ = verified_archive(root, env, modality)
        payload, poses = set(), set()
        with ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.filename.startswith(prefix) or not info.file_size:
                    continue
                part, _, name = info.filename[len(prefix):].partition('/')
                if not re.fullmatch(r'P\d{3}', part):
                    continue
                if name == 'pose_lcam_front.txt':
                    poses.add(part)
                if info.filename.endswith(suffix):
                    payload.add(part)
        if payload != poses:
            raise ValueError(f'{path}: pose/payload mismatch {sorted(payload ^ poses)}')
        inventory[modality] = payload
    return inventory


def available_parts(root, env):
    """Keep every sequence with RGB, depth and event payloads."""
    inventory = sequence_inventory(root, env)
    complete = set.intersection(*inventory.values())
    if not complete:
        raise ValueError(f'{env}: no complete sequences')
    return sorted(complete)


def default_sequences(root):
    """Return the default (train, val) lists: all sequences of the 12/3 envs.

    All three verified archives must exist for every one of the twelve training
    and three validation environments (45 archives).  Dynamic held-out
    environments are deliberately not required and never enter either list.
    """
    missing = []
    for env in REQUIRED_ENVIRONMENTS:
        for modality in MODALITIES:
            path = _archive(root, env, modality)
            if not path.is_file() or not _proof(path).is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            'Default TartanAir split needs all twelve training and three validation '
            'environments (45 verified archives); missing: ' + ', '.join(missing))
    train, val = [], []
    for env in TRAIN_ENVIRONMENTS:
        for part in available_parts(root, env):
            train.append(f'{env}/{part}')
    for env in DEV_ENVIRONMENTS:
        for part in available_parts(root, env):
            val.append(f'{env}/{part}')
    if not train or not val:
        raise ValueError('Default split needs both training and validation sequences')
    return train, val


class TartanAirSequence:
    """One TartanAir V2 sequence, exposed like the DSEC/EventScape loaders.

    ``pairs`` are successive native 10 Hz frames, ``ends`` maps each valid
    source frame to its event slice bounds, and ``frame(index)`` returns a
    (4,N) event packet (x, y, t_us, p) in the 640x480 event raster plus the
    224x168 RGB image at the same source frame.
    """

    def __init__(self, root, sequence, *, window_ms=EVENT_WINDOW_MS,
                 min_events=MIN_EVENTS, cache_root=CACHE_ROOT,
                 image_size=(RGB_HEIGHT, RGB_WIDTH)):
        self.root = Path(root)
        self.env, self.part = parse_sequence(sequence)
        self.sequence = f'{self.env}/{self.part}'
        self.window_ms = float(window_ms)
        if not self.window_ms > 0:
            raise ValueError('Causal event window must be positive')
        self.window_ns = int(round(self.window_ms * 1_000_000))
        self.min_events = int(min_events)
        self.cache = ensure_sequence(self.root, self.env, self.part, cache_root)
        self.image_dir = self.cache / 'image_lcam_front'
        self.depth_dir = self.cache / 'depth_lcam_front'
        self.event_path = self.cache / 'events_lcam_front.h5'
        self.pose_1khz_path = self.cache / 'pose_lcam_front.txt'            # events ZIP, 1 kHz
        self.pose_10hz_path = self.cache / 'pose_lcam_front_10hz.txt'       # image/depth ZIP, 10 Hz

        self.size = (EVENT_HEIGHT, EVENT_WIDTH)       # (h, w), voxelize convention
        self.native_size = (NATIVE_HEIGHT, NATIVE_WIDTH)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        if (self.image_size[0] <= 0 or self.image_size[1] <= 0 or
                self.image_size[1] * EVENT_HEIGHT != self.image_size[0] * EVENT_WIDTH):
            raise ValueError(f'RGB size must preserve the 4:3 event-raster aspect ratio, got {image_size}')
        self.k = K_EVENT.copy()
        self.k_native = K_NATIVE.copy()
        rgb_scale = self.image_size[1] / EVENT_WIDTH
        self.k_rgb = K_EVENT * rgb_scale
        self.k_rgb[2, 2] = 1.

        images = sorted(int(p.name[:6]) for p in self.image_dir.glob('*_lcam_front.png'))
        depths = sorted(int(p.name[:6]) for p in self.depth_dir.glob('*_lcam_front_depth.png'))
        if not images:
            raise FileNotFoundError(f'No images extracted for {self.sequence}')
        if images != depths:
            raise ValueError(f'Image/depth frame ids disagree for {self.sequence}')
        self.frame_ids = images
        self.frames = len(images)

        self._file = h5py.File(self.event_path, 'r')
        self._events = self._file['events']
        self._t = self._events['t']
        self._raw_ms_to_idx = self._file['ms_to_idx'][:] if 'ms_to_idx' in self._file else ()
        self.n_events = len(self._t)
        self.t_min_ns = int(self._t[0])
        self.t_max_ns = int(self._t[-1])
        # ms_to_idx in these files is not always an exact lower bound at a
        # millisecond boundary (some buckets are duplicated/skipped).  Build an
        # exact causal index once from t and cache it beside the sequence.
        max_value_ns = max(int(max(images) * POSE_PERIOD_NS), self.t_max_ns)
        max_bucket = int(max_value_ns // 1_000_000) + 3
        self._ms_lower_bound = self._load_or_build_ms_index(max_bucket + 1)

        # Valid source frame -> (lo, hi) event slice in [t-20ms, t).
        self.ends = {}
        for index in images:
            if not (self.image_dir / f'{index:06d}_lcam_front.png').is_file():
                continue
            end_ns = index * POSE_PERIOD_NS
            hi = self._lower_bound(end_ns)
            lo = self._lower_bound(end_ns - self.window_ns)
            if hi - lo >= self.min_events:
                self.ends[index] = (lo, hi)
        self.contiguous = set(self.ends)
        self.pairs = [(index, index + 1) for index in sorted(self.ends)
                      if index + 1 in self.ends]

    def _build_ms_lower_bound(self, length):
        """Exact lower-bound index at every millisecond, streaming through t."""
        targets = np.arange(length, dtype=np.int64) * 1_000_000
        out = np.empty(length, dtype=np.int64)
        next_bucket, previous_last = 0, None
        for start in range(0, self.n_events, 4_000_000):
            end = min(start + 4_000_000, self.n_events)
            chunk = self._t[start:end]
            if previous_last is not None and int(chunk[0]) < previous_last:
                raise ValueError(f'{self.sequence}: event timestamps are not monotonic')
            if len(chunk) > 1 and (np.diff(chunk) < 0).any():
                raise ValueError(f'{self.sequence}: event timestamps are not monotonic')
            previous_last = int(chunk[-1])
            available = int(np.searchsorted(targets[next_bucket:], previous_last, side='right'))
            if available:
                found = np.searchsorted(
                    chunk, targets[next_bucket:next_bucket + available], side='left')
                out[next_bucket:next_bucket + available] = start + found
                next_bucket += available
            if next_bucket == length:
                break
        if next_bucket < length:
            out[next_bucket:] = self.n_events
        return out

    def _load_or_build_ms_index(self, minimum_length):
        path = self.cache / 'events_ms_lower_bound.npy'
        meta_path = self.cache / 'events_ms_lower_bound.json'

        def load():
            if not path.is_file() or not meta_path.is_file():
                return None
            try:
                array = np.load(path, allow_pickle=False)
                meta = json.loads(meta_path.read_text())
            except Exception:
                return None
            if (int(meta.get('n_events', -1)) != self.n_events or
                    int(meta.get('t_min_ns', -1)) != self.t_min_ns or
                    int(meta.get('t_max_ns', -1)) != self.t_max_ns or
                    not meta.get('monotonic_t') or array.ndim != 1 or
                    len(array) < minimum_length):
                return None
            return array

        array = load()
        if array is None:
            lock_path = self.cache / '.events_index.lock'
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    array = load()
                    if array is None:
                        array = self._build_ms_lower_bound(minimum_length)
                        temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
                        with temporary.open('wb') as handle:
                            np.save(handle, array)
                        os.replace(temporary, path)
                        meta = {'n_events': self.n_events, 't_min_ns': self.t_min_ns,
                                't_max_ns': self.t_max_ns, 'monotonic_t': True}
                        meta_temporary = meta_path.with_name(
                            f'{meta_path.name}.{os.getpid()}.tmp')
                        meta_temporary.write_text(json.dumps(meta) + '\n')
                        os.replace(meta_temporary, meta_path)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        return array[:minimum_length]

    def _lower_bound(self, value_ns):
        """First event with t >= value_ns using the exact millisecond index."""
        value_ns = int(value_ns)
        if value_ns <= self.t_min_ns:
            return 0
        if value_ns > self.t_max_ns:
            return self.n_events
        bucket = value_ns // 1_000_000
        if value_ns % 1_000_000 == 0:
            return int(self._ms_lower_bound[bucket])
        lo = int(self._ms_lower_bound[bucket])
        hi = int(self._ms_lower_bound[bucket + 1])
        return lo + int(np.searchsorted(self._t[lo:hi], value_ns, side='left'))

    def window_bounds(self, index):
        if index not in self.ends:
            raise KeyError(f'Frame {index} is not a valid source end in {self.sequence}')
        return self.ends[index]

    def packet(self, index):
        """Causal events [t_frame-window, t_frame), in the 640x480 event raster.

        Coordinates are rescaled (u unchanged, v*0.75) and not cropped.  Times
        are microseconds relative to the source frame, hence strictly < 0.
        Polarity is the raw 0/1 ESIM polarity.
        """
        lo, hi = self.window_bounds(index)
        x = self._events['x'][lo:hi].astype(np.float32)
        y = self._events['y'][lo:hi].astype(np.float32)
        t = self._events['t'][lo:hi]
        p = self._events['p'][lo:hi].astype(np.float32)
        if x.size and (x.min() < 0 or x.max() >= NATIVE_WIDTH or
                       y.min() < 0 or y.max() >= NATIVE_HEIGHT):
            raise ValueError(f'{self.sequence}/frame {index:06d}: event extent outside 640x640 '
                             f'({x.min()}..{x.max()}, {y.min()}..{y.max()})')
        end_ns = index * POSE_PERIOD_NS
        if t.size and int(t.max()) >= end_ns:
            raise AssertionError(f'{self.sequence}/frame {index:06d}: future event in causal window')
        t_us = (t.astype(np.float64) - end_ns) / 1000.
        # Origin scaling keeps every event inside [0,640) x [0,480) exactly when
        # the audited extent is 0..639; no coordinate is dropped.
        return np.stack((x, y * (EVENT_HEIGHT / NATIVE_HEIGHT), t_us.astype(np.float32), p))

    def image_path(self, index):
        return self.image_dir / f'{index:06d}_lcam_front.png'

    def rgb(self, index):
        bgr = cv2.imread(str(self.image_path(index)), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (NATIVE_HEIGHT, NATIVE_WIDTH):
            raise ValueError(f'Invalid TartanAir image {self.image_path(index)}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (self.image_size[1], self.image_size[0]),
                          interpolation=cv2.INTER_AREA)

    def frame(self, index):
        packet = self.packet(index)
        rgb = self.rgb(index)
        return packet, rgb

    def depth_native(self, index):
        """Decode the packed float32 RGBA depth at native 640x640 (metres)."""
        path = self.depth_dir / f'{index:06d}_lcam_front_depth.png'
        png = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if png is None or png.ndim != 3 or png.shape[2] != 4 or png.shape[:2] != (NATIVE_HEIGHT, NATIVE_WIDTH):
            raise ValueError(f'Invalid TartanAir depth map {path}')
        packed = np.ascontiguousarray(
            png[..., 0].astype(np.uint32) |
            (png[..., 1].astype(np.uint32) << 8) |
            (png[..., 2].astype(np.uint32) << 16) |
            (png[..., 3].astype(np.uint32) << 24))
        return packed.view(np.float32)

    def depth(self, index):
        """Depth on the 640x480 event raster, nearest resample."""
        return cv2.resize(self.depth_native(index), (EVENT_WIDTH, EVENT_HEIGHT),
                          interpolation=cv2.INTER_NEAREST)

    def close(self):
        if getattr(self, '_file', None) is not None:
            self._file.close()
            self._file = None


def load_sequences(root, names, *, window_ms=EVENT_WINDOW_MS, cache_root=CACHE_ROOT):
    return {name: TartanAirSequence(root, name, window_ms=window_ms, cache_root=cache_root)
            for name in names}
