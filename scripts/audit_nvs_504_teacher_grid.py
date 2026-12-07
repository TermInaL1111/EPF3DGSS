"""Compare two RGB teacher resolutions with the same 504 event Gaussian student."""

import argparse
import json
from pathlib import Path

from audit_nvs_504 import ROOT, compare_resolutions, digest, index, read
from audit_nvs_504_rgb_objective import WORK as CONTROL, verify_run
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN

CANDIDATE = ROOT / 'teacher_grid'
DOMAINS = {'dsec': 21, 'eventscape': 463}


def audit(phase):
    train_phase = 'smoke' if phase=='smoke' else 'train'
    a = verify_run(504,train_phase)
    b = verify_run(504,train_phase,CANDIDATE/train_phase,CANDIDATE/'input.sha256')
    assert b[1].pop('rgb_teacher_image_size') == 504
    assert a[1] == b[1] and a[2] == b[2] and a[3].keys() == b[3].keys() and a[4] == b[4]
    assert (CANDIDATE/'input.sha256').read_bytes() == (CONTROL/'504.inputs.sha256').read_bytes()
    start_a = read(CONTROL / f'504_{train_phase}/val_000000.json')
    start_b = read(CANDIDATE / train_phase / 'val_000000.json')
    replay_error = max(abs(x['matched_psnr']-y['matched_psnr']) for x,y in zip(start_a,start_b,strict=True))
    assert replay_error < .002
    result = dict(config=dict(student_width=504, teacher_widths=[224,504]),
                  control=a[0], candidate=b[0], max_initial_error_db=replay_error)
    if phase=='smoke':
        return result
    result['validation'] = {
        domain:compare_resolutions((a[3],b[3]),[i for i in a[3] if i[0].startswith('Town')==(domain=='eventscape')])
        for domain in DOMAINS
    }
    for summary in result['validation'].values():
        summary['teacher_224'] = summary.pop('scores_224')
        summary['teacher_504'] = summary.pop('scores_504')
    deltas = [item['delta']['matched']['psnr'] for item in result['validation'].values()]
    result['rule'] = dict(max_short_regression_db=SHORT_PSNR_TOLERANCE,min_gain_one_domain_db=WIDE_PSNR_MIN_GAIN)
    result['selected'] = min(deltas)>=-SHORT_PSNR_TOLERANCE and max(deltas)>=WIDE_PSNR_MIN_GAIN
    if phase=='holdout':
        assert result['selected']
        cfg = read(CANDIDATE/'holdout/config.json')
        assert cfg['reference_sources'] and cfg['target_pixel_centers'] and cfg['steps']==0
        assert digest(Path(cfg['init_head']))==b[0]['weights_sha256']
        result['holdout'] = {}
        for domain,count in DOMAINS.items():
            rows = [index(read(folder/f'val_test_{domain}.json'),count)
                    for folder in (CONTROL/'504_holdout',CANDIDATE/'holdout')]
            assert rows[0].keys()==rows[1].keys()
            summary=compare_resolutions(rows,rows[0])
            summary['teacher_224'] = summary.pop('scores_224')
            summary['teacher_504'] = summary.pop('scores_504')
            result['holdout'][domain] = summary
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train','holdout'))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase),indent=2,allow_nan=False))
