"""Compare scale-only changes on fixed queries across source spans."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest, read
from summarize_depth_gauge import wide_metrics

ARMS = ('original', 'depth', 'joint')
OFFSETS = (2,12,24,50)


def summarize(run, cameras, references):
    manifest = read(cameras)
    assert manifest['source_offsets']==[0,50] and manifest['target_offsets']==[10,25,40,60]
    manifest_hash = digest(cameras)
    expected = {(name,span['frames'][0],span['frames'][j]):span['frames']
                for name,seq in manifest['sequences'].items() if seq['used_as_validation']
                for span in seq['windows'] for j in manifest['target_offsets']}
    assert len(expected)==72
    selection = read(references/'scale/selection.json')
    hashes = {'original':selection['initial_sha256'],
              **{a:selection['arms'][a]['training']['weights']['12000'] for a in ARMS[1:]}}
    metrics, first_packets = {}, {}
    for offset in OFFSETS:
        reports = {}
        for arm in ARMS:
            if offset==50:
                path = (references/'wide_controls/504_validation.json' if arm=='original' else
                        references/f'scale/{arm}_train/wide.json')
            else:
                path = run/arm/f'{offset}.json'
            p = read(path)
            assert p['weights_sha256']==hashes[arm] and p['camera_manifest_sha256']==manifest_hash
            assert p.get('gaussian_input_offsets',[0,50])==[0,offset]
            result = {(r['sequence'],r['sources'][0],r['target']):r for r in p['results']}
            assert len(p['results'])==len(result) and result.keys()==expected.keys()
            for key,r in result.items():
                seq,frames = (key[0],key[1]),expected[key]
                assert r['sources']==[frames[0],frames[offset]] and r['target']==frames[r['target_offset']]
                if offset!=50:
                    count = r['source_event_counts'][0]
                    assert first_packets.setdefault(seq,count)==count
            reports[arm] = result
        metrics[offset] = {}
        for group in ('all','query_plus60'):
            keys = [k for k,row in reports['original'].items() if group=='all' or row['target_offset']==60]
            buckets = {}
            for arm in ARMS:
                rows = [reports[arm][k] for k in keys]
                for key,r in zip(keys,rows,strict=True):
                    base = reports['original'][key]
                    assert r['depth_scored_pixels']==base['depth_scored_pixels']
                    if offset!=50:
                        assert r['source_event_counts']==base['source_event_counts']
                        assert r['source_elapsed_seconds']==base['source_elapsed_seconds']
                summary = wide_metrics(rows)
                summary['delta_psnr_db'] = {
                    kind:fmean(reports[arm][k]['scores'][kind]['psnr']-reports['original'][k]['scores'][kind]['psnr']
                               for k in keys)
                    for kind in ('epf_predicted','epf_zero')}
                buckets[arm] = summary
            metrics[offset][group] = buckets
    near = near_query(run.parent/'near',expected,manifest_hash,hashes,first_packets)
    return dict(camera_manifest_sha256=manifest_hash,weights_sha256=hashes,source_frame_offsets=OFFSETS,
                target_offsets=manifest['target_offsets'],metrics=metrics,near_query=near)


def near_query(folder, expected, manifest_hash, hashes, first_packets):
    near_keys = {(sequence, first, ids[4]): ids[2] for (sequence, first, _),ids in expected.items()}
    frames_by_arm = {}
    for arm in ARMS:
        p = read(folder/arm/'2.json')
        assert p['weights_sha256']==hashes[arm] and p['camera_manifest_sha256']==manifest_hash
        assert p['target_offsets']==[4] and p['gaussian_input_offsets']==[0,2]
        rows = {(r['sequence'],r['sources'][0],r['target']):r for r in p['results']}
        assert len(p['results'])==len(rows)==18 and rows.keys()==near_keys.keys()
        for key,row in rows.items():
            assert row['sources']==[key[1],near_keys[key]] and row['target_offset']==4
            assert row['source_event_counts'][0]==first_packets[key[:2]]
        frames_by_arm[arm] = rows
    original = frames_by_arm['original']
    return {arm:dict(metrics=wide_metrics(list(rows.values())),
                     delta_psnr_db={condition:fmean(rows[k]['scores'][condition]['psnr']
                                                      -original[k]['scores'][condition]['psnr'] for k in rows)
                                    for condition in ('epf_predicted','epf_zero')})
            for arm,rows in frames_by_arm.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run','cameras','references'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run,args.cameras,args.references),indent=2,allow_nan=False))
