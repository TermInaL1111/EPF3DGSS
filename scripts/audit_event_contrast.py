"""Check log-gray contrast against left events over the exact interval between source frames."""

import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence
from event_contrast import signed_event_counts
from eventscape_data import EventScapeArchive, EventScapeSequence


def linlog(gray):
    threshold = 20.
    return np.where(gray < threshold, gray * (np.log(threshold) / threshold),
                    np.log(np.maximum(gray, threshold)))


def compare(packet, gray, valid):
    signed, events_in_frame = signed_event_counts(packet, gray.shape[-2:])
    before, after = linlog(gray.astype(np.float64))
    delta = after - before
    active = valid & (signed != 0)
    counts, observed = signed[active], delta[active]
    if not counts.size:
        return dict(events_in_frame=events_in_frame, valid_pixels=int(valid.sum()), active_pixels=0,
                    cosine=None, same_sign_fraction=None, effective_slope=None)
    dot = float(np.dot(counts, observed))
    norm = np.linalg.norm(counts) * np.linalg.norm(observed)
    return dict(events_in_frame=events_in_frame, valid_pixels=int(valid.sum()), active_pixels=int(active.sum()),
                cosine=dot / float(norm) if norm > 0 else None,
                same_sign_fraction=float((counts * observed > 0).mean()),
                effective_slope=dot / float(np.dot(counts, counts)))


def eventscape_sample(sequence, first, last):
    packet, bounds = sequence.source_interval(first, last)
    gray = np.stack([cv2.cvtColor(sequence.rgb(i), cv2.COLOR_RGB2GRAY) for i in (first, last)])
    return packet, gray, np.ones_like(gray[0], dtype=bool), bounds.tolist()


def dsec_sample(sequence, first, last):
    packet, bounds = sequence.source_interval(first, last)
    depth = np.stack([sequence.depth(i, event=True) for i in (first, last)])
    gray, valid = sequence.event_gray_at((first, last), depth)
    return packet, 255 * gray, valid.all(axis=0), bounds.tolist()


def audit(dsec, eventscape, roster):
    raw = roster.read_bytes()
    groups = {'dsec': [], 'eventscape': []}
    with ExitStack() as stack:
        archive = stack.enter_context(closing(EventScapeArchive(eventscape)))
        sequences = {}
        for row in json.loads(raw):
            name, anchor = row['sequence'], row['frame']
            first, last = row['sources']
            if (first, last) != (anchor, anchor + 2) or row['target'] != anchor + 4:
                raise ValueError(f'Unexpected validation window {name}/{anchor}')
            synthetic = name.startswith('Town')
            if name not in sequences:
                sequences[name] = (EventScapeSequence(archive, name) if synthetic else
                                   stack.enter_context(closing(DSECTemporalGaussianSequence(dsec, name, target_offset=4))))
            sample = eventscape_sample if synthetic else dsec_sample
            event_packet, gray, valid, bounds = sample(sequences[name], first, last)
            metrics = compare(event_packet, gray, valid)
            groups['eventscape' if synthetic else 'dsec'].append(dict(
                sequence=name, frames=[first, last], source_interval_us=bounds,
                events_sha256=sha256(event_packet.tobytes()).hexdigest(),
                gray_sha256=sha256(gray.tobytes()).hexdigest(), mask_sha256=sha256(valid.tobytes()).hexdigest(),
                events=int(event_packet.shape[1]), **metrics))
    result = {}
    for name, count in (('dsec', 27), ('eventscape', 117)):
        rows = groups[name]
        if len(rows) != count or len({(r['sequence'], tuple(r['frames'])) for r in rows}) != count:
            raise ValueError(f'Unexpected fixed validation cohort for {name}')
        means = {metric: fmean(r[metric] for r in rows if r[metric] is not None)
                 for metric in ('cosine', 'same_sign_fraction', 'effective_slope', 'valid_pixels', 'active_pixels')}
        result[name] = dict(windows=count, window_equal=means, rows=rows)
    return dict(split='fixed_validation', interval='between source frame timestamps, left closed and right open',
                transfer='gray in [0,255], linlog with knee of 20',
                roster_sha256=sha256(raw).hexdigest(), domains=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('dsec', 'eventscape', 'roster', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.dsec, args.eventscape, args.roster), indent=2, allow_nan=False) + '\n')
