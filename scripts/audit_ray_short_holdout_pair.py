"""Compare audited short-window ray holdouts on the same queries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_selected_nvs_holdouts import METRICS, MODES, by_key, score_pairs
from summarize_ray_holdout import COUNTS


def audit(summary_path, control_report_dir, candidate_report_dir, control, candidate):
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[str(path)] = sha256(raw).hexdigest()
        return json.loads(raw)

    summary = read(summary_path)
    arms = [summary['arms'][arm] for arm in (control, candidate)]
    result = {}
    for domain, count in COUNTS.items():
        datasets = [by_key(read(root / f'val_test_{domain}.json'),
                           lambda row: (row['sequence'], row['frame']))
                    for root in (control_report_dir, candidate_report_dir)]
        base, followup = datasets
        if base.keys() != followup.keys() or len(base) != count or any(
                tuple(base[key][field] for field in ('sources', 'target'))
                != tuple(followup[key][field] for field in ('sources', 'target')) for key in base):
            raise ValueError(f'{domain}: query identities differ from the audited cohort')
        keys = sorted(base)
        result[domain] = {}
        for mode in MODES:
            values = [np.array([[rows[key][f'{mode}_{metric}'] for metric in METRICS] for key in keys])
                      for rows in datasets]
            for arm, scores in zip(arms, values, strict=True):
                expected = arm[domain]['scores'][mode]
                np.testing.assert_allclose(scores.mean(axis=0), [expected[metric] for metric in METRICS],
                                           rtol=0, atol=1e-10)
            result[domain][mode] = score_pairs(*values, [key[0] for key in keys],
                                                clustered=domain == 'eventscape')
    return dict(control=control, candidate=candidate, paired=result, input_sha256=hashes,
                camera_manifest_sha256=summary['camera_manifest_sha256'],
                weight_sha256={arm: row['weight_sha256'] for arm, row in zip((control, candidate), arms)},
                scope='Fixed held-out queries. The EventScape interval resamples sequences with fixed weights.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('summary', 'control_reports', 'candidate_reports'):
        parser.add_argument(name, type=Path)
    parser.add_argument('control')
    parser.add_argument('candidate')
    args = parser.parse_args()
    print(json.dumps(audit(args.summary, args.control_reports, args.candidate_reports,
                           args.control, args.candidate), indent=2, allow_nan=False))
