"""Supplement mixed training with paired source-span interventions."""

from hashlib import sha256
import json

import numpy as np

from dsec_data import DSECSequence
from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence


def load_span_training(path, split_dir, training_names):
    report = json.loads(path.read_bytes())
    for name in ('train', 'val', 'test'):
        contents = (split_dir / f'{name}.json').read_bytes()
        if sha256(contents).hexdigest() != report['split_sha256'][name]:
            raise ValueError(f'DSEC source-span split changed: {name}')
    sequences = report['sequences']
    if (report['split'] != 'train' or report['event_window_us'] != 50000
            or not sequences or not sequences.keys() <= set(training_names)
            or sequences.keys() & set(report['excluded_sequences'])):
        raise ValueError('Source-span supervision must use only original DSEC training sequences')
    variants = tuple((int(span), target)
                     for span, targets in report['source_span_to_targets'].items() if int(span) > 2
                     for target in targets)
    offsets = report['frame_offsets']
    if not variants or not {0, 2, *(step for pair in variants for step in pair)} <= set(offsets):
        raise ValueError('Source-span variants lack a source or query frame')
    return sequences, variants, offsets


class DSECSpanGaussianSequence(DSECTemporalGaussianSequence):
    """Both arms use the same anchor and RGB query; the second source can move."""

    def __init__(self, root, name, anchors, variants, offsets, varying_sources, query_policy=None):
        super().__init__(root, name, target_offset=4)
        self.indices = sorted(map(int, anchors))
        self.rows = {}
        for position, index in enumerate(self.indices):
            anchor = anchors[str(index)]
            if anchor['frames'] != [index + offset for offset in offsets]:
                raise ValueError(f'Invalid source-span anchor {name}/{index}')
            event_poses = np.asarray(anchor['event_c2w'], dtype=np.float64)
            rgb_poses = np.asarray(anchor['rgb_c2w'], dtype=np.float64)
            if any(poses.shape != (len(offsets), 4, 4) or not np.isfinite(poses).all()
                   for poses in (event_poses, rgb_poses)):
                raise ValueError(f'Invalid source-span cameras {name}/{index}')
            span, target = variants[position % len(variants)]
            if query_policy is not None:
                pair = anchor['query_pair']
                span, target = pair['source'], pair[query_policy]
                if not varying_sources or target in (0, span) or span not in offsets or target not in offsets:
                    raise ValueError(f'Invalid paired query policy for {name}/{index}')
            source = span if varying_sources else 2
            self.rows[index] = (index + source, index + target, event_poses[[0, offsets.index(source)]],
                                np.linalg.inv(self.rgb_from_event) @ rgb_poses[offsets.index(target)])

    def sample_frames(self, index):
        source, target, _, _ = self.rows[index]
        return [index, source], target

    def packet(self, view, index, *, end_offset_us=0):
        sources, _ = self.sample_frames(index)
        return DSECSequence.packet(self, 0, sources[view], end_offset_us=end_offset_us)

    def supervision(self, index):
        second, target, poses, query = self.rows[index]
        depth = np.stack([self.depth(frame, event=True) for frame in (index, second)])
        return depth, np.stack([self.event_k] * 2), poses, query, self.rgb_k, self.gray(target)

    def event_gray_supervision(self, index, depth):
        sources, _ = self.sample_frames(index)
        return self.event_gray_at(sources, depth)
