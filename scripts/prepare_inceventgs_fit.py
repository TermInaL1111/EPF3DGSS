"""Materialize a fitted event prefix without the query packets or query images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def prepare(clip, output, count):
    source = clip / 'export.json'
    metadata = json.loads(source.read_text())
    times = np.loadtxt(clip / 'poses_ts.txt', ndmin=1)
    poses = np.loadtxt(clip / 'traj.txt', ndmin=2)
    images = sorted((clip / 'images').glob('*.jpg'))
    if not 6 <= count < len(times) or (len(times),) * 3 != (len(metadata['frame_ids']), len(poses), len(images)):
        raise ValueError('The source manifest, timestamps, poses and images must describe one valid fitted prefix')
    digest = sha256(source.read_bytes()).hexdigest()
    if output.exists():
        recorded = json.loads((output / 'export.json').read_text())
        if recorded['source_export_sha256'] != digest or len(recorded['frame_ids']) != count:
            raise ValueError('Existing fitted input has a different source or boundary')
        return
    stream = Path('event_threshold_0.1/gray_events_data.npy')
    events = np.load(clip / stream, mmap_mode='r')
    end = int(np.searchsorted(events[:, 2], times[count-1]))
    if end != sum(metadata['event_counts_per_interval'][:count-1]):
        raise ValueError('Event file and source export manifest disagree on the fitted event count')
    metadata.update(frame_ids=metadata['frame_ids'][:count],
                    event_counts_per_interval=metadata['event_counts_per_interval'][:count-1],
                    event_count=end, seconds=float(times[count-1]), source_export_sha256=digest,
                    original_clip=str(clip), rgb_target_protocol='Blank RGB placeholders for fitting loader')
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / 'fit'
        (staged / stream.parent).mkdir(parents=True)
        (staged / 'images').mkdir()
        w, h = metadata['image_size']
        blank = np.zeros((h,w,3), dtype=np.uint8)
        placeholder = staged / 'images' / images[0].name
        if not cv2.imwrite(str(placeholder), blank):
            raise OSError(f'Cannot write {placeholder}')
        for image in images[1:count]:
            (staged / 'images' / image.name).hardlink_to(placeholder)
        np.savetxt(staged / 'poses_ts.txt', times[:count], fmt='%.9f')
        np.savetxt(staged / 'traj.txt', poses[:count])
        np.save(staged / stream, events[:end], allow_pickle=False)
        (staged / 'export.json').write_text(json.dumps(metadata, indent=2) + '\n')
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('count', type=int)
    args = parser.parse_args()
    prepare(args.clip, args.output, args.count)
