"""Audit parallax, query placement and support in the frozen training pairs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def describe(pairs):
    measures = {}
    for mode in ('near', 'far'):
        def support(pair):
            return [fraction for fraction, _ in pair[f'{mode}_support'] if fraction >= .30]

        measures[mode] = dict(
            median_parallax_deg=median(p[f'{mode}_degrees'] for p in pairs),
            median_target_fraction_of_source_interval=median(p[mode] / p['source'] for p in pairs),
            median_frames_to_nearest_source=median(min(p[mode], p['source'] - p[mode]) for p in pairs),
            median_best_frustum_support=median(max(support(p)) for p in pairs),
            supported_by_two_sources=sum(len(support(p)) == 2 for p in pairs),
            query_offset_histogram=dict(sorted(Counter(p[mode] for p in pairs).items())))
    return dict(pairs=len(pairs), source_span_histogram=dict(sorted(Counter(p['source'] for p in pairs).items())),
                far_later_than_near=sum(p['far'] > p['near'] for p in pairs),
                same_half_of_source_interval=sum((p['near'] <= p['source'] / 2) == (p['far'] <= p['source'] / 2)
                                                for p in pairs),
                **measures)


def audit(raw):
    manifest = json.loads(raw)
    if manifest['split'] != 'train' or set(manifest['sequences']) & set(manifest['excluded_sequences']):
        raise ValueError('Query pairs must be drawn from training only')
    by_sequence = {}
    pairs = []
    for name, sequence in manifest['sequences'].items():
        cohort = []
        for anchor, row in sequence['anchors'].items():
            pair = row['query_pair']
            expected = [int(anchor) + o for o in manifest['frame_offsets']]
            if row['frames'] != expected or not pair['near_degrees'] < pair['far_degrees']:
                raise ValueError(f'Frame or angle mismatch in {name}/{anchor}')
            for mode in ('near', 'far'):
                angles = [angle for fraction, angle in pair[f'{mode}_support'] if fraction >= .30]
                if (not 0 < pair[mode] < pair['source'] or not angles or min(angles) != pair[f'{mode}_degrees']):
                    raise ValueError(f'Query must be interpolated with supported parallax in {name}/{anchor}')
            cohort.append(pair)
        by_sequence[name] = describe(cohort)
        pairs.extend(cohort)
    return dict(query_manifest_sha256=sha256(raw).hexdigest(), split='train',
                pooled=describe(pairs), by_sequence=by_sequence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    args = parser.parse_args()
    raw = args.pairs.read_bytes()
    if args.pairs.suffix == '.gz':
        raw = gzip.decompress(raw)
    print(json.dumps(audit(raw), indent=2, allow_nan=False))
