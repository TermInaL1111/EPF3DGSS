"""Recompute Town05 geometry means and compare the fixed historical scoring support."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest


ROOT = Path('results')
BASE = ROOT / 'warm_geometry_refinement/eventscape_original_geometry.json'
DSEC = ROOT / 'monocular_geometry/deja_audit_1204/full_504.json'
METRICS = ('unscaled_absrel', 'absrel', 'delta1', 'point_absrel', 'ate_m', 'pose_auc20')
CALIBRATED = ('calibrated_point_absrel', 'calibrated_point_inlier25')


def audit(path):
    old, new = [json.loads(p.read_text()) for p in (BASE, path)]
    dsec = json.loads(DSEC.read_text())
    assert new['geometry_input_grid'] == dsec['size'] == [504, 378]
    assert new['sha256']['student'] == dsec['sha256']['student']
    for key in ('clip_views', 'recurrent_steps', 'max_depth_m', 'windows', 'candidate_windows',
                'camera_reference', 'pointmap_grid'):
        assert old[key] == new[key], key
    rows = [{(r['sequence'], r['start']): r for r in report['rows']} for report in (old, new)]
    assert len(rows[0]) == len(rows[1]) == 948 and rows[0].keys() == rows[1].keys()
    mismatched_support = sum(rows[0][key]['valid_pixels'] != rows[1][key]['valid_pixels'] for key in rows[0])
    results = {}
    for width, report in ((224, old), (504, new)):
        metrics = METRICS + CALIBRATED if width == 504 else METRICS
        values = {name: fmean(r['realm'][name] for r in report['rows']) for name in metrics}
        assert all(math.isclose(value, report['summary']['realm'][name], abs_tol=1e-12)
                   for name, value in values.items())
        results[str(width)] = values
    return {
        'windows': 948,
        'identical_count_windows': 948 - mismatched_support,
        'support_check': 'Matching window identities and counts of valid scoring pixels',
        'input_sha256': new['sha256'],
        'report_sha256': {'224': digest(BASE), '504': digest(path)},
        'scores': results,
        '504_minus_224': ({key: results['504'][key] - results['224'][key] for key in METRICS}
                          if mismatched_support == 0 else {}),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('full', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.full), indent=2, allow_nan=False))
