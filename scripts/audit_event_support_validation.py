"""Stratify fixed validation queries by coverage in their source event packets."""

import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_validation_event_gain import index
from dsec_data import DSECSequence
from eventscape_data import EventScapeArchive, EventScapeSequence


SHAPE = (640, 480)
SHORT_ORIGINAL = 'warm_geometry_interpolation/original/val_000000.json'
WIDE_ORIGINAL = 'warm_geometry_swap/dsec.json'
FEATURE = 'feature_readout/validation_1203/train'
MULTISCALE = 'gaussian_adapters/validation_1203/multiscale_train'
COLOR = 'gaussian_adapters/validation_1203/control_train'
SCALE = 'depth_gauge/validation_1203/scale_train'
QK = 'qk_band/tap_swap_validation_1203'


def packet_support(packet):
    x, y, _, _ = packet
    width, height = SHAPE
    keep = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    cells = x[keep].astype(np.int64) + width * y[keep].astype(np.int64)
    return dict(events=int(keep.sum()), active_pixels=len(np.unique(cells)))


def group_queries(queries):
    grouped = {}
    for key in queries:
        name, sources = (key[0], (key[1], key[1] + 2)) if len(key) == 2 else key[:2]
        grouped.setdefault((name, sources), []).append(key)
    return grouped


def metrics_for_bins(anchors, support, reference, candidates):
    ordered = sorted(anchors, key=lambda key: (fmean(view['active_pixels'] for view in support[key]), key))
    strata = {}
    for label, bucket in zip(('low', 'middle', 'high'), np.array_split(np.arange(len(ordered)), 3), strict=True):
        keys = [key for i in bucket for key in anchors[ordered[i]]]
        occupied = [fmean(view['active_pixels'] for view in support[ordered[i]]) for i in bucket]
        gains = {}
        for name, (scores, control) in candidates.items():
            deltas = [(scores[key][0] - control[key][0], scores[key][1] - control[key][1]) for key in keys]
            gains[name] = dict(real_delta_db=fmean(real for real, _ in deltas),
                               zero_delta_db=fmean(zero for _, zero in deltas),
                               paired_event_delta_db=fmean(real - zero for real, zero in deltas))
        strata[label] = dict(anchors=len(bucket), queries=len(keys), active_fraction=fmean(occupied) / np.prod(SHAPE),
                             active_pixels_range=[min(occupied), max(occupied)],
                             original_real_psnr=fmean(reference[key][0] for key in keys),
                             original_zero_psnr=fmean(reference[key][1] for key in keys), changes=gains)
    return strata


def audit(results, dsec_root, es_zip):
    hashes = {}

    def load(path):
        raw = (results / path).read_bytes()
        hashes[path] = sha256(raw).hexdigest()
        return json.loads(raw)

    cameras = load('dsec_wide_nvs/cameras.json')
    zurich = {name for name, row in cameras['sequences'].items() if row['used_as_validation']}
    short_ref = index(load(SHORT_ORIGINAL), wide=False)

    def wide_rows(path, suffix='', reference=False):
        data = load(path)
        if data['camera_manifest_sha256'] != hashes['dsec_wide_nvs/cameras.json']:
            raise ValueError(f'{path}: different DSEC cameras')
        rows = data['results']
        if reference:
            rows = [row for row in rows if row['sequence'] in zurich]
        return index(rows, wide=True, suffix=suffix)

    wide_ref = wide_rows(WIDE_ORIGINAL, reference=True)
    short_arms = {}
    wide_arms = {}
    for label, folder in (('feature_readout', FEATURE), ('multiscale', MULTISCALE), ('color', COLOR), ('scale', SCALE)):
        short_arms[label] = index(load(f'{folder}/val_012000.json'), wide=False)
        wide_arms[label] = wide_rows(f'{folder}/wide_validation.json')
    for label in ('lowpass', 'highpass'):
        short_arms[label] = index(load(f'{QK}/{label}/short/val_000000.json'), wide=False, suffix='_features')
        wide_arms[label] = wide_rows(f'{QK}/{label}/wide.json', '_features')
    if (len(short_ref) != 144 or len(wide_ref) != 72
            or any(x.keys() != short_ref.keys() for x in short_arms.values())
            or any(x.keys() != wide_ref.keys() for x in wide_arms.values())):
        raise ValueError('Common validation query cohort changed')

    anchors = {
        'dsec_short': group_queries(key for key in short_ref if key[0] in zurich),
        'eventscape_short': group_queries(key for key in short_ref if key[0].startswith('Town')),
        'dsec_wide': group_queries(wide_ref),
    }
    if [len(group) for group in anchors.values()] != [27, 117, 18]:
        raise ValueError('Validation source anchors changed')
    support = {}
    sources = {}
    with ExitStack() as stack:
        archive = stack.enter_context(closing(EventScapeArchive(es_zip)))
        for groups in anchors.values():
            for key in groups:
                name, frames = key
                if name.startswith('Town'):
                    if name not in sources:
                        sources[name] = EventScapeSequence(archive, name)
                    packets = [sources[name].packet(frame).astype(np.float64) for frame in frames]
                    for packet in packets:
                        packet[:2] *= np.array([640/512, 480/256])[:, None]
                else:
                    if name not in sources:
                        sources[name] = stack.enter_context(closing(
                            DSECSequence(dsec_root, name, window_us=50000, monocular=True)))
                    packets = [sources[name].packet(0, frame) for frame in frames]
                support[key] = [packet_support(packet) for packet in packets]

    def controls(arms, reference):
        return {name: (rows, arms['color'] if name == 'multiscale' else reference)
                for name, rows in arms.items() if name != 'color'}

    bins = {name: metrics_for_bins(anchors[name], support, reference, controls(arms, reference))
            for name, reference, arms in (
                ('dsec_short', short_ref, short_arms), ('eventscape_short', short_ref, short_arms),
                ('dsec_wide', wide_ref, wide_arms))}
    return dict(protocol='tertiles from mean active source-event pixels, ranked within validation cohort',
                bins=bins, input_sha256=hashes,
                source_support=[dict(sequence=name, source_frames=frames, packets=packets)
                                for (name, frames), packets in sorted(support.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('results', 'dsec_root', 'eventscape_val_zip', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = audit(args.results, args.dsec_root, args.eventscape_val_zip)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
