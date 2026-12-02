"""Check the paired benchmarks with the unmodified upstream PSNR program."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def write_gray_rgb(folder, frames):
    folder.mkdir()
    for i, frame in enumerate(frames):
        Image.fromarray(np.repeat(frame[..., None], 3, axis=2)).save(folder / f'{i:04}.png')


def audit(upstream, paths):
    clips = {}
    for path in paths:
        record = json.loads(path.read_text())
        payload = path.with_suffix('.npz')
        if (digest(payload) != record['float_renders']['sha256']
                or record['fit_event_count'] != record['fit_event_count_on_disk']
                or len(record['results']) != 4):
            raise ValueError(f'The paired evidence differs from {path}')
        methods = {}
        with np.load(payload, allow_pickle=False) as data, TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            target = data['target']
            write_gray_rgb(temporary / 'target', target)
            for method, measurement in record['metrics'].items():
                prediction = data[method]
                direct_psnr = float(np.mean(-10*np.log10(((prediction-target/255.)**2).mean(axis=(1,2)))))
                metrics = measurement['metrics']
                if abs(direct_psnr-metrics['direct']['psnr']) > 1e-5:
                    raise ValueError(f'{path}, {method}: direct frame-average PSNR differs')
                decoded = np.clip(prediction, 0, 1)*255
                source = temporary / method
                write_gray_rgb(source, decoded.astype(np.uint8))
                completed = subprocess.run([sys.executable, str(upstream), str(source), str(temporary/'target')],
                                           text=True, capture_output=True, check=True)
                official = float(completed.stdout.splitlines()[-1])
                pooled = metrics['log_affine']['psnr_pooled']
                if abs(official-pooled) > 1e-6:
                    raise ValueError(f'{path}, {method}: official pooled PSNR {official} differs from {pooled}')
                methods[method] = dict(direct_frame_mean_psnr=direct_psnr,
                                       aligned_frame_mean_psnr=metrics['log_affine']['psnr'],
                                       official_aligned_pooled_psnr=official,
                                       stored_aligned_pooled_psnr=pooled)
        clips[path.parent.name] = dict(dataset=record['dataset'], queries=len(target),
                                        fit_events=record['fit_event_count'],
                                        frame_ids=[item['frame_id'] for item in record['results']],
                                        dimensions=record['query_image_size'], methods=methods)
    means = {}
    for domain in sorted({clip['dataset'] for clip in clips.values()}):
        entries = [row for row in clips.values() if row['dataset'] == domain]
        means[domain] = {
            method: fmean(entry['methods'][method]['official_aligned_pooled_psnr'] for entry in entries)
            for method in ('inceventgs','epf')
        }
    return dict(upstream_script_sha256=digest(upstream), clips=clips, mean_scene_pooled_psnr=means)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    result = audit(args.upstream, sorted(args.paths))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
