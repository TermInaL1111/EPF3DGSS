"""Measure how reference source poses affect the frozen 224/504 render gap."""

import argparse
import json
from pathlib import Path

from audit_nvs_504 import digest, index, read, scores
from audit_nvs_pixel_attributes import WORK as PIXEL_WORK
from run_nvs_head_224 import WORK


def summarize(work, pixel_work):
    checkpoint = pixel_work / 'pixel_train/step_012000.pt'
    validation = {
        224: work / 'pixel_transfer/val_000000.json',
        504: pixel_work / 'pixel_train/val_012000.json',
    }
    records, hashes = {}, {}
    for width, predicted in validation.items():
        reference = work / f'pixel_reference_{width}/val_000000.json'
        options = read(reference.with_name('config.json'))
        assert options['reference_sources'] and options['validation_only'] and options['steps'] == 0
        assert Path(options['init_head']) == checkpoint and options.get('image_size', 224) == width
        a, b = [index(read(path), 144) for path in (predicted, reference)]
        assert a.keys() == b.keys()
        for key in a:
            assert all(a[key][field] == b[key][field] for field in ('sources', 'target', 'matched_source_depth_pixels'))
            assert abs(a[key]['matched_source_depth_absrel'] - b[key]['matched_source_depth_absrel']) < 1e-5
        records[width] = {'predicted': a, 'reference': b}
        hashes[width] = {'predicted': digest(predicted), 'reference': digest(reference)}
    assert records[224]['predicted'].keys() == records[504]['predicted'].keys()
    result = {}
    for domain in ('dsec', 'eventscape'):
        keys = [key for key in records[224]['predicted'] if key[0].startswith('Town') == (domain == 'eventscape')]
        table = {width: {pose: scores({key: rows[key] for key in keys}) for pose, rows in group.items()}
                 for width, group in records.items()}
        gaps = {pose: {mode: table[504][pose][mode]['psnr'] - table[224][pose][mode]['psnr']
                       for mode in ('matched', 'zero')} for pose in ('predicted', 'reference')}
        result[domain] = dict(queries=len(keys), scores=table, gap_504_minus_224_db=gaps)
    return dict(checkpoint_sha256=digest(checkpoint), validation_sha256=hashes, domains=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--pixel-work', type=Path, default=PIXEL_WORK)
    args = parser.parse_args()
    print(json.dumps(summarize(args.work, args.pixel_work), indent=2, allow_nan=False))
