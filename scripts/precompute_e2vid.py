"""Precompute E2VID on the source packets of the registered appearance diagnostic."""

import argparse
from contextlib import ExitStack, closing
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence
from e2vid_source_intensity import E2VIDSourceIntensity
from eventscape_gaussian_data import EventScapeArchive, EventScapeGaussianSequence


def source_history(source, view, frame, count):
    if isinstance(source, DSECTemporalGaussianSequence):
        return [source.packet(view, frame, end_offset_us=offset * source.window_us)
                for offset in range(count, 0, -1)]
    index = frame + source.source_offsets[view]
    return [source.packet(view, frame - offset) for offset in range(min(count, index), 0, -1)]


def check_timestamps(source, view, frame, packets):
    if isinstance(source, DSECTemporalGaussianSequence):
        starts = range(len(packets) - 1, -1, -1)
        times = [packet[2] - offset * source.window_us
                 for packet, offset in zip(packets, starts, strict=True)]
    else:
        end = source.sequence.times[frame + source.source_offsets[view]] * 1e6
        times = [packet[2] - end for packet in packets]
    elapsed = np.concatenate(times)
    if elapsed.size and (elapsed.max() > 0 or np.any(np.diff(elapsed) < 0)):
        raise ValueError(f'Non-causal or unsorted events at {frame}/{view}')
    return float(-elapsed.min()) if elapsed.size else 0.0


def compute(args):
    saved = json.loads(args.cohort.read_text())['results']
    dsec = json.loads((args.dsec_cameras / 'test.json').read_text())['sequences']
    es = json.loads((args.eventscape_cameras / 'test.json').read_text())['sequences']
    network = E2VIDSourceIntensity(args.weights,'cuda' if torch.cuda.is_available() else 'cpu')
    images, identities, observations = [], [], []
    with ExitStack() as stack:
        eventscape = stack.enter_context(closing(EventScapeArchive(args.eventscape / 'Town05_test.zip')))
        sequences = {}
        for domain, spec in saved.items():
            for sequence, frame in spec['source_windows']:
                if sequence not in sequences:
                    if domain == 'dsec':
                        dataset = stack.enter_context(closing(DSECTemporalGaussianSequence(
                            args.dsec, sequence, dsec[sequence]['cameras'], target_offset=4)))
                    else:
                        dataset = EventScapeGaussianSequence(eventscape, sequence, es[sequence], target_offset=4)
                    sequences[sequence] = dataset
                source = sequences[sequence]
                if frame not in source.indices:
                    raise ValueError(f'Source reconstruction is outside the locked cohort: {sequence}/{frame}')
                reconstructions, view_records = [], []
                for view in (0, 1):
                    packet = source.packet(view, frame)
                    history = source_history(source, view, frame, args.history_packets)
                    timespan = check_timestamps(source, view, frame, [*history, packet])
                    reconstructions.append(network(packet, history=history))
                    view_records.append(dict(event_counts=[p.shape[1] for p in [*history, packet]],
                                             lookback_us=timespan))
                value = torch.stack(reconstructions)
                if not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite E2VID result at {sequence}/{frame}')
                images.append(value.cpu().numpy().astype(np.float16))
                identities.append([sequence,frame])
                observations.append(view_records)
    with args.weights.open('rb') as stream:
        weights = file_digest(stream,'sha256').hexdigest()
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    record = dict(
        source='official E2VID lightweight', upstream_commit=commit, weights_sha256=weights,
        protocol='DSEC contiguous 50 ms packets; EventScape native packets; reset per source',
        history_packets=args.history_packets, windows=identities, observations=observations,
    )
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(record), intensity=np.stack(images))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','cohort','dsec','dsec_cameras','eventscape','eventscape_cameras','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--history-packets', type=int, default=0)
    args = parser.parse_args()
    if args.history_packets < 0:
        parser.error('--history-packets must be nonnegative')
    compute(args)
