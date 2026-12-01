"""Check that the matched adaptation differs only by its frozen RGB teacher loss."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean


ARMS = ('depth_supervised','depth_with_rgb_teacher')
METRICS = ('absrel','delta1','unscaled_absrel','unscaled_delta1','point_absrel','point_inlier25','ate_m',
           'pose_auc3','pose_auc20','pose_auc30')


def check(run):
    configs, batches, initial, outputs = [], [], [], {}
    keys = ('step','epoch','sequence','frames','K','curriculum_epoch')
    for arm in ARMS:
        folder = run/arm
        config = json.loads((folder/'config.json').read_text())
        rows = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
        if [row['step'] for row in rows]!=list(range(1,config['schedule_steps']+1)):
            raise ValueError(f'{arm}: incomplete step schedule')
        if not config['supervised_depth'] or any(row['sequence'] not in config['train'] for row in rows):
            raise ValueError(f'{arm}: invalid supervised training split')
        weight = config['distill_weight']
        if weight!=({'depth_supervised':0.,'depth_with_rgb_teacher':1.}[arm]):
            raise ValueError(f'{arm}: incorrect frozen-teacher objective')
        if not weight and any(row['distill']!=0. for row in rows):
            raise ValueError('No-teacher arm received a distillation gradient')
        configs.append({key:value for key,value in config.items() if key not in ('out','distill_weight')})
        batches.append([tuple(row[key] for key in keys) for row in rows])
        digest = (folder/'initial_adapter_sha256.txt').read_text().strip()
        initial.append(digest)
        with (folder/'latest.pt').open('rb') as stream:
            outputs[arm] = dict(steps=len(rows),initial_adapter_sha256=digest,
                                checkpoint_sha256=file_digest(stream,'sha256').hexdigest())
    if configs[0]!=configs[1] or batches[0]!=batches[1] or initial[0]!=initial[1]:
        raise ValueError('Arms differ in initialization, optimizer schedule, or input batches')
    return outputs


def geometry_summary(run, full):
    counts = {'dsec':207,'eventscape':948,'mvsec':72}
    report = {}
    for domain in counts:
        if domain=='mvsec':
            raw = [json.loads((run/f'mvsec_{arm}.json').read_text())['rows'] for arm in ARMS]
            keys = ('flight','start','frames','valid_pixels')
            cohort = [[tuple(row[k] for k in keys) for row in rows] for rows in raw]
            if cohort[0]!=cohort[1]:
                raise ValueError('MVSEC arms do not share the same frame and depth cohort')
            rows_by_arm = dict(zip(ARMS,raw,strict=True))
        else:
            raw = json.loads((run/f'{domain}_geometry.json').read_text())['rows']
            rows_by_arm = {arm:[row[arm] for row in raw] for arm in ARMS}
        count = len(rows_by_arm[ARMS[0]])
        if not count or (full and count!=counts[domain]):
            raise ValueError(f'{domain}: incomplete geometry report')
        averages = {arm:{metric:fmean(row[metric] for row in rows) for metric in METRICS}
                    for arm,rows in rows_by_arm.items()}
        delta = {metric:averages[ARMS[1]][metric]-averages[ARMS[0]][metric] for metric in METRICS}
        report[domain] = dict(windows=count,methods=averages,teacher_minus_supervised=delta)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--evaluated',action='store_true')
    parser.add_argument('--full-cohort',action='store_true')
    args = parser.parse_args()
    result = check(args.run)
    if args.evaluated:
        result = dict(training=result,geometry=geometry_summary(args.run,args.full_cohort))
    print(json.dumps(result,indent=2,allow_nan=False))
