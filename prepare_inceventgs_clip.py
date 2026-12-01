"""Export local DSEC or EventScape clips for the upstream IncEventGS Replica loader."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dsec_data import DSECSequence, camera_matrix, indexed_lower_bound
from evaluate_dsec_temporal_geometry import rgb_remap
from eventscape_data import EventScapeArchive, EventScapeSequence
from eventscape_gaussian_data import NATIVE_K


def dsec_clip(args, reference):
    indices = reference['frames']
    with closing(DSECSequence(args.root, args.sequence, monocular=True)) as source:
        times = source.times[indices]
        stream = source.files[0]['events']
        t = stream['t']
        offset = source.offsets[0]
        start, stop = (indexed_lower_bound(t, source.millisecond_indices[0], int(at)-offset)
                       for at in (times[0], times[-1]))
        sl = slice(start, stop)
        xy = np.rint(source.maps[0][stream['y'][sl], stream['x'][sl]])
        events = np.column_stack((xy, t[sl].astype(np.int64)+offset, stream['p'][sl]))
        grid, overlap = rgb_remap(source.calib)
        images = []
        for index in indices:
            path = source.root / f'images/left/rectified/{index:06}.png'
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(path)
            images.append(cv2.remap(gray, grid, None, cv2.INTER_LINEAR))
        k = camera_matrix(source.calib['intrinsics']['camRect0']['camera_matrix'])
    return indices, times, np.asarray(reference['event_c2w']), events, images, k, overlap


def eventscape_clip(args, reference):
    with closing(EventScapeArchive(args.root)) as archive:
        source = EventScapeSequence(archive, args.sequence)
        indices = list(range(args.start, args.start+len(reference)+1))
        # EventScape frame timestamps are seconds, whereas the packet timestamps are µs.
        times = source.times[indices]*1e6
        events = np.concatenate([source.packet(index).T for index in indices[1:]])
        images = [cv2.cvtColor(source.rgb(index), cv2.COLOR_RGB2GRAY) for index in indices]
    poses = np.stack([np.eye(4), *(camera['c2w'] for camera in reference)])
    return indices, times, poses, events, images, NATIVE_K, np.ones(images[0].shape, dtype=bool)


def export(args):
    manifest = json.loads(args.reference.read_text())
    reference = manifest['sequences'][args.sequence][str(args.start)]
    reader = dsec_clip if args.dataset == 'dsec' else eventscape_clip
    indices, times, poses, events, images, k, overlap = reader(args, reference)
    h,w = images[0].shape
    x,y,t,p = events.T
    if not np.isin(p, (-1,0,1)).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Invalid polarities or frame times')
    valid = ((x>=0) & (x<w) & (y>=0) & (y<h) & (t>=times[0]) & (t<times[-1]))
    relative_times = (times-times[0])/1e6
    event_times = (t[valid]-times[0])/1e6
    order = np.argsort(event_times, kind='stable')
    converted = np.column_stack((x[valid], y[valid], event_times, np.where(p[valid]>0,1,-1)))[order]
    boundaries = np.searchsorted(converted[:,2], relative_times)
    counts = np.diff(boundaries)
    if (counts == 0).any() or poses.shape != (len(indices),4,4) or not np.isfinite(poses).all():
        raise ValueError('Every camera interval requires events and a finite reference pose')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        clip = Path(tmp)/'clip'
        frames = clip/'images'
        event_folder = clip/'event_threshold_0.1'
        frames.mkdir(parents=True)
        event_folder.mkdir()
        for index, image in enumerate(images):
            if not cv2.imwrite(str(frames/f'frame{index:06}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY,100]):
                raise OSError(f'Could not write frame {index}')
        np.savetxt(clip/'poses_ts.txt', relative_times, fmt='%.9f')
        np.savetxt(clip/'traj.txt', poses.reshape(-1,16))
        np.save(event_folder/'gray_events_data.npy', converted)
        np.save(clip/'rgb_support.npy', overlap)
        info = dict(dataset=args.dataset, sequence=args.sequence, frame_ids=indices,
                    reference_source=str(args.reference), reference=manifest['reference'],
                    image_size=[w,h], intrinsics=k.tolist(), event_count=len(converted),
                    event_counts_per_interval=counts.tolist(), seconds=float(relative_times[-1]),
                    event_columns=['x','y','relative_time_seconds','signed_polarity'],
                    rgb_target_protocol=('rotation-only RGB remap for smoke test' if args.dataset=='dsec'
                                         else 'native EventScape grayscale'))
        (clip/'export.json').write_text(json.dumps(info,indent=2)+'\n')
        clip.rename(args.out)
    print(args.out, len(indices), 'frames,', len(converted), 'events', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('dsec','eventscape'))
    parser.add_argument('root', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('sequence')
    parser.add_argument('start', type=int)
    parser.add_argument('out', type=Path)
    export(parser.parse_args())
