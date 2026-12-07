"""Audit two frozen-504 metric-scale training objectives and score validation."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import ROOT, digest, index, read
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames, short_metrics, training_order, wide_metrics

WORK = ROOT / 'scale'


def audit(phase):
    smoke = phase == 'smoke'
    initial = ROOT / 'visibility_train/step_012000.pt'
    validation = (index(read(WORK/'depth_base/val_000000.json'),4) if smoke else
                  index(read(ROOT/'visibility_train/val_012000.json'),144))
    results, orders = {}, []
    for arm in ('depth','joint'):
        folder = WORK / f'{arm}_{phase}'
        cfg = read(folder/'config.json')
        assert cfg['depth_gauge_training']=='scale' and cfg['image_size']==504
        assert cfg.get('depth_gauge_render_weight',0)==(32 if arm=='joint' else 0)
        assert Path(cfg['init_head'])==initial
        check = training_order(folder,phase)
        orders.append(check.pop('schedule'))
        baseline = index(read(folder/'val_000000.json'),4 if smoke else 144)
        rows = index(read(folder/f'val_{24 if smoke else 12000:06d}.json'),len(baseline))
        assert baseline.keys()==rows.keys()
        for key in baseline:
            assert abs(baseline[key]['matched_psnr']-validation[key]['matched_psnr'])<.002
        results[arm] = dict(training=check)
        if smoke:
            replay = index(read(WORK/f'{arm}_replay/val_000000.json'),4)
            assert rows.keys()==replay.keys()
            residual = max(abs(rows[k][field]-replay[k][field]) for k in rows
                           for field in ('matched_psnr','zero_psnr'))
            assert residual<.002
            results[arm]['max_replay_psnr_error_db'] = residual
        else:
            assert set(rows)==set(validation)
            results[arm]['short'] = {}
            for domain in ('dsec','eventscape'):
                keys = [k for k in rows if k[0].startswith('Town')==(domain=='eventscape')]
                m = short_metrics([rows[k] for k in keys])
                original = short_metrics([baseline[k] for k in keys])
                m['delta_psnr_db'] = {mode:m['nvs'][mode]['psnr']-original['nvs'][mode]['psnr']
                                      for mode in ('matched','zero')}
                m['original_depth'] = original['depth']
                results[arm]['short'][domain] = m
            original = read(ROOT/'wide_controls/504_validation.json')
            report = read(folder/'wide.json')
            assert report['camera_manifest_sha256']==original['camera_manifest_sha256']
            assert report['weights_sha256']==check['weights']['12000']
            source, target = [{frames(r):r for r in obj['results']} for obj in (original, report)]
            assert len(source)==len(target)==72 and source.keys()==target.keys()
            results[arm]['wide'] = {}
            for name in ('all','extrapolation'):
                keys = [k for k in source if name=='all' or k[-1]>50]
                v = wide_metrics([target[k] for k in keys])
                v['delta_psnr_db'] = {key:fmean(target[k]['scores'][key]['psnr']-source[k]['scores'][key]['psnr']
                                               for k in keys) for key in ('epf_predicted','epf_zero')}
                results[arm]['wide'][name] = v
            results[arm]['eligible'] = (
                min(v['delta_psnr_db']['matched'] for v in results[arm]['short'].values())>=-SHORT_PSNR_TOLERANCE
                and results[arm]['wide']['all']['delta_psnr_db']['epf_predicted']>=WIDE_PSNR_MIN_GAIN
                and results[arm]['wide']['extrapolation']['delta_psnr_db']['epf_predicted']>=0)
    assert orders[0]==orders[1]
    return dict(initial_sha256=digest(initial), arms=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train'))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase),indent=2,allow_nan=False))
