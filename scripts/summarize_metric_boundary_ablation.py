"""Check all depth/NVS cohort matches and aggregate the three-domain ablation."""

import argparse
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean


NVS_METRICS = ('psnr','ssim','lpips_vgg','lpips_alex')
DEPTH_METRICS = ('absrel','delta1','unscaled_absrel','unscaled_delta1','boundary_absrel')
RENDER_ARMS = ('matched','zero','boundary_geometry','boundary_temporal',
               'boundary_temporal_metric','boundary_temporal_metric_meters')
DEPTH_ARMS = ('dvlt','geometry','temporal','temporal_metric')


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def compare_depth(path, domain, protocol, checkpoint):
    report = load(path)
    rows = report['rows']
    if (report['dataset']!=domain or report['geometry_sha256']!=protocol['geometry_sha256'] or
            report['boundary_sha256']!=checkpoint or report['boundary_steps']!=protocol['updates_per_arm']):
        raise ValueError(f'{domain}: depth evaluation used different artifacts')
    if len(rows)!=len({(row['sequence'],row['index']) for row in rows}):
        raise ValueError(f'{domain}: repeated depth sample')
    for arm in DEPTH_ARMS:
        for metric in DEPTH_METRICS:
            values = [row[arm][metric] for row in rows if row[arm][metric] is not None]
            if values and (not all(map(isfinite,values)) or not isclose(fmean(values),report['summary'][arm][metric])):
                raise ValueError(f'{domain}: {arm} {metric} fails replay')
    return dict(windows=len(rows),maximum_depth_m=report['cap_m'],statistics=report['summary'])


def compare_render(rows, original, domain):
    native = domain=='mvsec'
    fields = ('flight','start','target') if native else ('sequence','frame')
    cohort = [tuple(row[key] for key in fields) for row in rows]
    if cohort!=[tuple(row[key] for key in fields) for row in original] or len(cohort)!=len(set(cohort)):
        raise ValueError(f'{domain}: renderer did not use the same ordered held-out windows')

    def score(row, arm, metric):
        return row[arm][metric] if native else row[f'{arm}_{metric}']

    errors = {}
    for arm in ('matched','zero'):
        errors[arm] = {metric:max(abs(score(row,arm,metric)-score(ref,arm,metric))
                                  for row,ref in zip(rows,original,strict=True)) for metric in NVS_METRICS}
    if any(value>.001 for arm in errors.values() for value in arm.values()):
        raise ValueError(f'{domain}: reproduced baseline exceeds a 0.001 per-window tolerance')
    stats = {arm:{metric:fmean(score(row,arm,metric) for row in rows) for metric in NVS_METRICS}
             for arm in RENDER_ARMS}
    improvements = {arm:{metric:stats[arm][metric]-stats['matched'][metric] for metric in NVS_METRICS}
                    for arm in RENDER_ARMS}
    return dict(windows=len(rows),statistics=stats,delta_vs_matched=improvements,baseline_replay_error=errors)


def summarize(run, original, checkpoint):
    path = run/'training/config.json'
    protocol = load(path)
    samples = protocol['samples']
    if (len(samples)!=protocol['updates_per_arm'] or
            len(samples)!=len({(row['sequence'],row['index']) for row in samples})):
        raise ValueError('Training arms must share unique ordered windows')
    arch = digest(checkpoint)
    results = {}
    for domain in ('dsec','eventscape','mvsec'):
        name = 'mvsec.json' if domain=='mvsec' else f'val_test_{domain}.json'
        path = run/'mvsec_nvs.json' if domain=='mvsec' else run/'render_dsec_eventscape'/name
        results[domain] = dict(depth=compare_depth(run/f'{domain}_depth.json',domain,protocol,arch),
                               nvs=compare_render(load(path),load(original/name),domain))
    return dict(geometry_sha256=protocol['geometry_sha256'],boundary_sha256=arch,
                training_steps=protocol['updates_per_arm'],metric_weight=protocol['metric_weight'],results=results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','baseline','checkpoint','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.run,args.baseline,args.checkpoint),indent=2,allow_nan=False)+'\n')
