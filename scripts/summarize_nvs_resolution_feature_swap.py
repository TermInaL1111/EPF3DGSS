"""Audit paired frozen renders with the DVLT feature resolution isolated."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from audit_nvs_504 import digest, index, read, scores
from audit_nvs_pixel_attributes import WORK as PIXEL_WORK, compare_geometry
from run_nvs_head_224 import WORK


def summarize(work, pixel_work):
    references = {224: work/'pixel_transfer/val_000000.json', 504: pixel_work/'pixel_train/val_012000.json'}
    weight = pixel_work/'pixel_train/step_012000.pt'
    result = {}
    for width, donor in ((224, 504), (504, 224)):
        folder = work / f'pixel_features_{width}_from_{donor}'
        config = read(folder/'config.json')
        path = folder/'val_000000.json'
        assert Path(config['init_head']) == weight and config['feature_resolution'] == donor
        assert config.get('image_size', 224) == width and config['validation_only'] and config['steps'] == 0
        expected = index(read(references[width]), 144)
        actual = index(read(path), 144)
        compare_geometry(expected, actual)
        assert max(abs(actual[k][f'{mode}_psnr'] - expected[k][f'{mode}_psnr'])
                   for k in actual for mode in ('matched', 'zero')) < .002
        for row in actual.values():
            for mode in ('matched', 'zero'):
                swapped = row[f'{mode}_features']
                assert swapped['feature_image_size'] == [donor*3//4, donor]
                assert swapped['gaussian_count'] == row[f'{mode}_gaussian_count']
                assert len(swapped['projected_tap_mean_abs_delta']) == 4
                assert all(value > 0 for value in swapped['projected_tap_mean_abs_delta'])
        domains = {}
        for domain in ('dsec', 'eventscape'):
            rows = {key:row for key,row in actual.items() if key[0].startswith('Town') == (domain == 'eventscape')}
            original = scores(rows)
            swapped = {mode: {metric: fmean(row[f'{mode}_features'][metric] for row in rows.values())
                              for metric in ('psnr', 'ssim', 'lpips_vgg')} for mode in ('matched', 'zero')}
            domains[domain] = dict(queries=len(rows), original=original, swapped=swapped,
                                   delta_psnr={mode: swapped[mode]['psnr'] - original[mode]['psnr']
                                               for mode in ('matched', 'zero')})
        delta = max(row[f'{mode}_features']['centers_max_abs_delta_m']
                    for row in actual.values() for mode in ('matched', 'zero'))
        result[width] = dict(donor=donor, domains=domains, max_center_delta_m=delta,
                             reference_sha256=digest(references[width]), records_sha256=digest(path))
    return dict(checkpoint_sha256=digest(weight), recipient_resolution=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--pixel-work', type=Path, default=PIXEL_WORK)
    args = parser.parse_args()
    print(json.dumps(summarize(args.work, args.pixel_work), indent=2, allow_nan=False))
