"""Separate direct appearance inputs from the all-zero event control."""

from collections import defaultdict
import json
from statistics import fmean

import numpy as np

from audit_nvs_504 import METRICS, ROOT, digest, index, read

DOMAINS = ('dsec','eventscape')
CONDITIONS = ('matched','zero','zero_appearance')


def score(rows, condition):
    return {metric:fmean(row[f'{condition}_{metric}'] for row in rows) for metric in METRICS}


def sequence_interval(rows):
    strata = defaultdict(list)
    for key,value in rows.items():
        strata[key[0]].append(value)
    sums = np.array([sum(values) for values in strata.values()])
    counts = np.array([len(values) for values in strata.values()])
    if len(sums) < 2:
        return None
    ids = np.random.default_rng(11).integers(0,len(sums),size=(10000,len(sums)))
    sampled = sums[ids].sum(1) / counts[ids].sum(1)
    return np.quantile(sampled,[.025,.975]).tolist()


def compare(data, names):
    report = {}
    for arm,rows in data.items():
        report[arm] = dict(scores={condition:score(rows.values(),condition) for condition in names},
                           zero_beats_real=sum(row['zero_psnr']>row['matched_psnr'] for row in rows.values()))
        if 'zero_appearance' in names:
            report[arm]['oracle'] = {condition:{key:fmean(r[f'{condition}_photometric_oracle'][key] for r in rows.values())
                                                for key in ('prediction_mean','target_mean','offset','contrast','affine_psnr')}
                                     for condition in ('matched','zero')}
    delta = {k:(data[504][k]['matched_psnr']-data[504][k]['zero_psnr'])
               -(data[224][k]['matched_psnr']-data[224][k]['zero_psnr']) for k in data[224]}
    return dict(windows=len(delta),sequences=len({key[0] for key in delta}),results=report,
                event_advantage_delta_db=fmean(delta.values()),resampling_interval_db=sequence_interval(delta))


def run():
    root = ROOT / 'appearance_audit'
    objective = ROOT / 'rgb_objective'
    validation = {}
    holds = {}
    hashes = {}
    for width in (224,504):
        config = read(root / str(width) / 'config.json')
        path = objective / f'{width}_train/step_012000.pt'
        assert config['init_head']==str(path)
        hashes[width] = digest(path)
        assert config.get('image_size',224)==width and config['reference_sources'] and config['target_pixel_centers']
        rows = index(read(root / str(width) / 'val_000000.json'),144)
        expected = index(read(objective / f'{width}_train/val_012000.json'),144)
        assert rows.keys()==expected.keys()
        for row in rows.values():
            assert row['matched_gaussian_count']==row['zero_appearance_gaussian_count']
        validation[width] = rows
        holds[width] = {domain:index(read(objective / f'{width}_holdout/val_test_{domain}.json'),count)
                        for domain,count in [('dsec',21),('eventscape',463)]}
    assert validation[224].keys()==validation[504].keys()
    for domain in DOMAINS:
        assert holds[224][domain].keys()==holds[504][domain].keys()
    val = {domain:compare({width:{key:r for key,r in rows.items() if
                                 key[0].startswith('Town') == (domain=='eventscape')}
                           for width,rows in validation.items()},CONDITIONS) for domain in DOMAINS}
    holdout = {domain:compare({width:domain_rows[domain] for width,domain_rows in holds.items()},
                              ('matched','zero')) for domain in DOMAINS}
    return dict(checkpoints_sha256=hashes,validation=val,holdout=holdout)


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
