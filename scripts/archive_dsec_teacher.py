"""Verify and archive the frozen RGB DVLT evaluation on the original 207 DSEC clips."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean


def verify(run, original, teacher_weights):
    report = json.loads(run.read_text())
    previous = json.loads(original.read_text())
    settings = ('clip_views','event_window_ms','max_depth_m','recurrent_steps','pose_reference')
    if any(report[key]!=previous[key] for key in settings):
        raise ValueError('Teacher and archived student geometry use different protocols')
    arms = tuple(previous['scores'])+('teacher',)
    if set(report['scores'])!=set(arms) or not report.get('teacher_protocol'):
        raise ValueError('Expected frozen RGB teacher and all five archived student arms')
    rows, old = report['rows'], previous['rows']
    if len(rows)!=207 or len(old)!=207 or report['windows']!=207 or report['lidar_windows']!=207:
        raise ValueError('Expected complete pose references for all 207 windows')
    sequence_ids = {(row['sequence'],tuple(row['frames'])) for row in rows}
    if len(sequence_ids)!=207:
        raise ValueError('Duplicate DSEC windows')
    reduced = 0
    for row, archived in zip(rows,old,strict=True):
        if (any(row[key]!=archived[key] for key in ('sequence','start','frames','labelled_pixels')) or
                not 16<=row['scored_pixels']<=archived['scored_pixels']):
            raise ValueError(f'Mismatched cohort or shared depth support at {row["sequence"]}/{row["start"]}')
        reduced += row['scored_pixels'] < archived['scored_pixels']
    averages = {}
    expected_metrics = set(next(iter(previous['scores'].values())))
    for arm in arms:
        if report['scores'][arm].keys()!=expected_metrics:
            raise ValueError(f'Missing paired geometry metrics for {arm}')
        scores = {}
        for metric, recorded in report['scores'][arm].items():
            samples = [row[arm][metric] for row in rows]
            if not all(map(isfinite,samples)):
                raise ValueError(f'Nonfinite {arm}/{metric}')
            average = fmean(samples)
            if not isclose(average,recorded,rel_tol=1e-13,abs_tol=1e-13):
                raise ValueError(f'Archived {arm}/{metric} does not reproduce')
            scores[metric] = average
        averages[arm] = scores
    with teacher_weights.open('rb') as stream:
        weight_hash = sha256()
        for block in iter(lambda:stream.read(1024*1024),b''):
            weight_hash.update(block)
    pixel_total = sum(row['scored_pixels'] for row in rows)
    old_pixels = sum(row['scored_pixels'] for row in old)
    return dict(windows=207, sequences=len({row['sequence'] for row in rows}),
                windows_with_reduced_support=reduced, scored_pixels=pixel_total, original_scored_pixels=old_pixels,
                teacher_weights_sha256=weight_hash.hexdigest(), report_sha256=sha256(run.read_bytes()).hexdigest(),
                scores=averages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','original','teacher_weights','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    manifest = verify(args.run,args.original,args.teacher_weights)
    args.output.mkdir(parents=True,exist_ok=True)
    for name, payload in (('dsec_18frame_teacher.json',args.run.read_bytes()),
                          ('dsec_18frame_teacher_summary.json',(json.dumps(manifest,indent=2,allow_nan=False)+'\n').encode())):
        target = args.output/name
        if target.exists() and target.read_bytes()!=payload:
            raise FileExistsError(f'Existing archive differs: {target}')
        temporary = target.with_suffix('.json.tmp')
        temporary.write_bytes(payload)
        temporary.replace(target)
