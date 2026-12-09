"""Report domain-equal and window-equal means for the fixed short-window holdout."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean


DOMAINS = ('dsec', 'eventscape')
METRICS = ('psnr', 'ssim', 'lpips_vgg')
COUNTS = {'dsec': 21, 'eventscape': 463}


def summarize(sources):
    arms, provenance = {}, {}
    for path in sources:
        with path.open('rb') as stream:
            provenance[str(path)] = file_digest(stream, 'sha256').hexdigest()
        report = json.loads(path.read_text())
        for arm, row in report['arms'].items():
            assert arms.setdefault(arm, row) == row
    result = {}
    for arm, row in arms.items():
        assert all(row[domain]['queries'] == COUNTS[domain] for domain in DOMAINS)
        values = {}
        for mode in ('matched', 'zero'):
            domains = {domain: row[domain]['scores'][mode] for domain in DOMAINS}
            values[mode] = {
                **domains,
                'domain_equal': {metric: fmean(d[metric] for d in domains.values()) for metric in METRICS},
                'window_equal': {metric: fmean(
                    (domains[domain][metric] for domain in DOMAINS),
                    weights=(COUNTS[domain] for domain in DOMAINS),
                ) for metric in METRICS},
            }
        result[arm] = {'weight_sha256': row['weight_sha256'], 'scores': values}
    return {'queries': COUNTS, 'sources_sha256': provenance, 'arms': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs='+', help='Audited holdout summaries for one geometry resolution')
    args = parser.parse_args()
    print(json.dumps(summarize(args.sources), indent=2, allow_nan=False))
