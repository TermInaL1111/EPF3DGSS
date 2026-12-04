"""Verify the locked paired cohort and aggregate results by scene and data split."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from statistics import fmean


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def summarize(manifest, runs, out):
    cohort = json.loads(manifest.read_text())
    scenes, missing = {}, []
    for expected in cohort['cohorts']:
        clip = expected['clip']
        workspace = runs/f'{clip}_holdout{len(expected["fitted_frames"])}'
        report = workspace/'paired.json'
        if not report.exists():
            missing.append(clip)
            continue
        data = json.loads(report.read_text())
        time_span = abs(expected['event_span_seconds']-data['fit_seconds'])
        keys = dict(dataset='dataset',sequence='sequence',fitted_frames='fit_frames',
                    event_count='fit_event_count',event_sha256='fit_event_sha256',config_sha256='inc_config_sha256')
        if any(expected[a]!=data[b] for a,b in keys.items()) or time_span>1e-6:
            raise ValueError(f'{clip}: evaluated prefix differs from the locked prefix')
        targets = [row['frame_id'] for row in data['results']]
        if targets!=expected['target_frames'] or len(targets)!=4:
            raise ValueError(f'{clip}: evaluated targets differ from the locked holdout')
        if digest(workspace/'paired.npz')!=data['float_renders']['sha256']:
            raise ValueError(f'{clip}: render checksum mismatch')
        if digest(workspace/'clip_config.yaml')!=data['inc_config_sha256']:
            raise ValueError(f'{clip}: config checksum mismatch')
        scenes[clip] = dict(sequence=data['sequence'],dataset=data['dataset'],split=expected['split'],
                            fit_frame_count=len(data['fit_frames']),query_count=len(targets),
                            event_count=data['fit_event_count'],event_span_seconds=data['fit_seconds'],
                            methods={name:{name_:result[name_] for name_ in ('metrics','seconds','ate_m')}
                                     for name,result in data['metrics'].items()})
        dest = out/clip
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('paired.json','paired.npz','paired.png','clip_config.yaml'):
            shutil.copyfile(workspace/name,dest/name)
    datasets = {}
    for name in sorted({entry['dataset'] for entry in cohort['cohorts']}):
        completed = [entry for entry in scenes.values() if entry['dataset']==name]
        result = dict(registered=sum(entry['dataset']==name for entry in cohort['cohorts']),
                      completed=len(completed),targets=sum(entry['query_count'] for entry in completed))
        if completed:
            metrics = {}
            for model in completed[0]['methods']:
                metrics[model] = {}
                for mode, values in completed[0]['methods'][model]['metrics'].items():
                    metrics[model][mode] = {metric:fmean(entry['methods'][model]['metrics'][mode][metric]
                                                        for entry in completed) for metric in values}
            result['scene_mean_metrics'] = metrics
        datasets[name] = result
    out.mkdir(parents=True,exist_ok=True)
    aggregate = dict(locked_cohort_sha256=digest(manifest),missing=missing,scenes=scenes,datasets=datasets,
                     aggregation='unweighted scene-level mean; each scene has four scored targets')
    (out/'comparison.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False)+'\n')
    return aggregate


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','run','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.manifest,args.run,args.out)['datasets'],indent=2))
