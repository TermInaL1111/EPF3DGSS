"""Report domain-equal and window-equal means for the fixed short-window holdout."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean


DOMAINS = ('dsec', 'eventscape')
METRICS = ('psnr', 'ssim', 'lpips_vgg')
COUNTS = {'dsec': 21, 'eventscape': 463}


def aggregate_short_scores(row):
    assert all(row[domain]['queries'] == COUNTS[domain] for domain in DOMAINS)
    values = {}
    for mode in ('matched', 'zero'):
        domains = {domain: row[domain]['scores'][mode] for domain in DOMAINS}
        metrics = (*METRICS, 'lpips_alex') if all('lpips_alex' in scores for scores in domains.values()) else METRICS
        values[mode] = {
            **domains,
            'domain_equal': {metric: fmean(d[metric] for d in domains.values()) for metric in metrics},
            'window_equal': {metric: fmean(
                (domains[domain][metric] for domain in DOMAINS),
                weights=(COUNTS[domain] for domain in DOMAINS),
            ) for metric in metrics},
        }
    return values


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
        result[arm] = {'weight_sha256': row['weight_sha256'], 'scores': aggregate_short_scores(row)}
    return {'queries': COUNTS, 'sources_sha256': provenance, 'arms': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs='+', help='Audited holdout summaries for one geometry resolution')
    args = parser.parse_args()
    print(json.dumps(summarize(args.sources), indent=2, allow_nan=False))
