"""Audit two frozen-504 metric-scale training objectives and score validation."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import ROOT, digest, index, read
from select_geometry_interpolation import SHORT_PSNR_TOLERANCE, WIDE_PSNR_MIN_GAIN
from summarize_depth_gauge import frames, short_metrics, training_order, wide_metrics

WORK = ROOT / 'scale'


def audit(phase, vary_span=False):
    smoke = phase == 'smoke'
    work = ROOT/'scale_span_training' if vary_span else WORK
    arms = ('short','varying') if vary_span else ('depth','joint')
    initial = ROOT / 'visibility_train/step_012000.pt'
    validation = (index(read(WORK/'depth_base/val_000000.json'),4) if smoke else
                  index(read(ROOT/'visibility_train/val_012000.json'),144))
    results, orders, varied_sources, targets = {}, [], {}, []
    for arm in arms:
        folder = work / f'{arm}_{phase}'
        cfg = read(folder/'config.json')
        assert cfg['depth_gauge_training']=='scale' and cfg['image_size']==504
        assert cfg.get('depth_gauge_render_weight',0)==(32 if vary_span or arm=='joint' else 0)
        assert Path(cfg['init_head'])==initial
        check = training_order(folder,phase)
        order = check.pop('schedule')
        orders.append([row[:3] for row in order] if vary_span else order)
        if vary_span:
            assert cfg['dsec_span_sources']==arm
            assert cfg['dsec_span_training_sha256']==digest(Path(cfg['dsec_span_training']))
            logs = [json.loads(record) for record in (folder/'train.jsonl').read_text().splitlines()]
            rows = [row for row in logs if 'sources' in row]
            targets.append([(row['step'],row['sources'][0],row['target']) for row in rows])
            varied_sources[arm] = [row['sources'][1]-row['sources'][0] for row in rows]
        baseline = index(read(folder/'val_000000.json'),4 if smoke else 144)
        rows = index(read(folder/f'val_{24 if smoke else 12000:06d}.json'),len(baseline))
        assert baseline.keys()==rows.keys()
        for key in baseline:
            assert abs(baseline[key]['matched_psnr']-validation[key]['matched_psnr'])<.002
        results[arm] = dict(training=check)
        if smoke:
            replay = index(read(work/f'{arm}_replay/val_000000.json'),4)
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
    report = dict(initial_sha256=digest(initial), arms=results)
    if vary_span:
        assert targets[0] and targets[0]==targets[1]
        assert set(varied_sources['short'])=={2} and set(varied_sources['varying'])<={12,24,50}
        report['source_spans'] = {arm:{str(span):count for span,count in span_counts(values)}
                                  for arm,values in varied_sources.items()}
        if not smoke:
            domains = results['short']['short']
            report['varying_minus_short'] = {
                'short':{d:results['varying']['short'][d]['nvs']['matched']['psnr']-domains[d]['nvs']['matched']['psnr']
                         for d in domains},
                'wide':{d:results['varying']['wide'][d]['nvs']['epf_predicted']['psnr']
                          -results['short']['wide'][d]['nvs']['epf_predicted']['psnr']
                        for d in results['short']['wide']},
            }
    return report


def span_counts(values):
    from collections import Counter

    return sorted(Counter(values).items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('smoke','train'))
    parser.add_argument('--vary-span',action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.phase,args.vary_span),indent=2,allow_nan=False))
