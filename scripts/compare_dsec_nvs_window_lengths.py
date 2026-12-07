"""Compare temporal input lengths on the same DSEC wide-view validation queries."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest, read
from summarize_depth_gauge import frames, wide_metrics


def report(root, manifest_path):
    manifest = read(manifest_path)
    assert manifest['event_window_us']==50000
    manifest_hash = digest(manifest_path)
    source_offsets = manifest['source_offsets']
    expected = {(seq,tuple(window['frames'][i] for i in source_offsets),window['frames'][target],target)
                for seq,item in manifest['sequences'].items() if item['used_as_validation']
                for window in item['windows'] for target in manifest['target_offsets']}
    assert len(expected)==72
    summary = {}
    for width in (224,504):
        summary[width] = {}
        original = read(root / f'{width}_validation.json')
        weights = original['weights_sha256']
        for ms, filename in ((20, '20ms'), (50, 'validation'), (100, '100ms')):
            source = read(root / f'{width}_{filename}.json')
            assert source.get('event_window_us', 50000)==1000*ms
            assert source['camera_manifest_sha256']==manifest_hash and source['weights_sha256']==weights
            indexes = {frames(record):record for record in source['results']}
            assert len(source['results'])==len(indexes) and indexes.keys()==expected
            assert all(row.get('input_image_size', [168,224])==[width*3//4,width] for row in indexes.values())
            groups = {'all':list(indexes.values()), 'extrapolation':[row for key,row in indexes.items()
                                                                    if key[-1]>source_offsets[-1]]}
            summary[width][ms] = {name:wide_metrics(rows) for name,rows in groups.items()}
            for name,rows in groups.items():
                for label in ('epf_predicted','epf_zero'):
                    summary[width][ms][name].setdefault('photometry',{})[label] = {
                        stat:fmean(row['target_fitted_photometry'][label][stat] for row in rows)
                        for stat in ('prediction_mean','target_mean','affine_psnr')}
    return dict(cameras_sha256=manifest_hash,source_offsets=source_offsets,resolutions=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('run','cameras'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run,args.cameras),indent=2,allow_nan=False))
