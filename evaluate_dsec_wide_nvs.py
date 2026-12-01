"""Evaluate frozen EPF and official EvGGS on the same wide DSEC target cameras."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import mean

import cv2
import numpy as np
import torch

from dsec_data import DSECSequence, camera_matrix, rectified_transform, resize_intrinsics
from image_metrics import PerceptualMetrics, gray_metrics


def on_gpu(array):
    return torch.as_tensor(array, device='cuda', dtype=torch.float32)


def epf_renderer(args):
    from event_dvlt import EventDVLT, load_scene_weights, render, voxelize
    from event_field import EventField

    model = EventDVLT(args.assets).cuda().eval()
    steps, use_f3 = load_scene_weights(model, torch.load(args.weights, map_location='cpu', weights_only=True))
    fields = [EventField(args.repository, args.assets / 'f3.pth', stride) for stride in (4, 8)] if use_f3 else []

    def scene(packets, source_k, poses, reference_depth=None):
        voxel = torch.stack([voxelize(p) for p in packets])[None].cuda()
        feature, detail = (tuple(torch.stack([encoder(p) for p in packets])[None].cuda()
                                 for encoder in fields) if fields else
                           (voxel.new_zeros((1,2,32,96,128)), voxel.new_zeros((1,2,32,240,320))))
        intrinsics = on_gpu(resize_intrinsics(source_k, (640, 480), (224, 168)))[None, None].expand(1, 2, -1, -1)
        clouds = {}
        for label, inputs, reference in (
            ('epf_predicted', (voxel, feature, detail), None),
            ('epf_reference', (voxel, feature, detail), poses[None]),
            ('epf_zero', tuple(torch.zeros_like(t) for t in (voxel, feature, detail)), None),
        ):
            x, f, detail_f = inputs
            with torch.autocast('cuda', dtype=torch.bfloat16):
                clouds[label] = model(x.float(), f.float(), detail_field=detail_f.float(),
                                      steps=steps, source_cameras=(intrinsics, reference),
                                      return_geometry=reference_depth is not None and label=='epf_predicted')
        metadata = {}
        if reference_depth is not None:
            from nvs_geometry_controls import reference_controls

            variants, metadata = reference_controls(clouds['epf_predicted'], poses[None], reference_depth)
            for label, (pose, options) in variants.items():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    clouds[f'epf_{label}'] = model(voxel.float(), feature.float(), detail_field=detail.float(),
                                                   steps=steps, source_cameras=(intrinsics, pose), **options)

        def views(query, k):
            return {label: render(cloud, query[None], k[None]).clamp(0, 1) for label, cloud in clouds.items()}

        return views, metadata

    return scene


def evggs_renderer(args):
    from evaluate_evggs import camera_batch, event_input

    sys.path.insert(0, str(args.repository))
    sys.argv = [sys.argv[0]]
    os.chdir(args.repository)
    if 'int' not in np.__dict__:
        np.int = int  # Upstream voxelizer uses the pre-1.24 alias.
    from lib.dataset.Ev3D import ReadEventFromH5
    from lib.network import EventGaussian
    from lib.renderer import depth2pc, pts2render

    loader = ReadEventFromH5.__new__(ReadEventFromH5)
    loader.H, loader.W = 480, 640
    model = EventGaussian().cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True)['network'])

    def scene(packets, source_k, poses, reference_depth=None):
        inputs = {}
        k = on_gpu(source_k)
        k[:2, 2] += .5
        for packet, frame, voxel in zip(packets, ('leframe', 'reframe'), ('left_voxel', 'right_voxel'), strict=True):
            inputs[frame], inputs[voxel] = event_input(packet, loader, slice(None))
        cloud = model(inputs)
        for key, pose in zip(('lview', 'rview'), poses, strict=True):
            cloud[key]['pts'] = depth2pc(cloud[key]['depth'], torch.linalg.inv(pose[None]), k[None])

        def views(query, k):
            cloud['target'] = camera_batch(k, query, 480, 640, 200.)
            return {'evggs': pts2render(cloud, [0., 0., 0.])[:, 0].clamp(0, 1)}

        return views, {}

    return scene


@torch.inference_mode()
def evaluate(args):
    manifest = json.loads(args.cameras.read_text())
    build = epf_renderer(args) if args.method == 'epf' else evggs_renderer(args)
    perceptual = PerceptualMetrics('cuda')
    rows = []
    offsets = manifest['source_offsets']
    if offsets != [0, 50]:
        raise ValueError('Expected sources separated by 50 frames')
    for name, sequence in manifest['sequences'].items():
        if args.sequences and name not in args.sequences:
            continue
        with closing(DSECSequence(args.root, name, window_us=manifest['event_window_us'], monocular=True)) as source:
            intrinsics = source.calib['intrinsics']
            event_k = camera_matrix(intrinsics['camRect0']['camera_matrix'])
            rgb_cal = intrinsics['camRect1']
            rgb_k = on_gpu(resize_intrinsics(camera_matrix(rgb_cal['camera_matrix']),
                                             rgb_cal['resolution'], (640, 480)))
            rgb_k[:2, 2] += .5
            event_from_rgb = on_gpu(np.linalg.inv(rectified_transform(source.calib, 1, 0)))
            for span in sequence['windows'][:args.per_sequence]:
                frames = span['frames']
                packets = [source.packet(0, frames[o]) for o in offsets]
                event_poses = on_gpu(np.asarray(span['event_c2w'])[offsets])
                reference_depth = None
                if args.geometry_controls:
                    from evaluate_dsec_temporal_geometry import reference_depth as read_depth

                    reference_depth = on_gpu(np.stack([read_depth(source,frames[o]) for o in offsets]))[None]
                    reference_depth.masked_fill_((reference_depth < .1) | (reference_depth > 50), 0)
                views, metadata = build(packets, event_k, event_poses, reference_depth)
                for offset in manifest['target_offsets']:
                    index = frames[offset]
                    target_path = source.root / f'images/left/rectified/{index:06}.png'
                    gray = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
                    target = on_gpu(cv2.resize(gray, (640, 480), interpolation=cv2.INTER_AREA))[None] / 255
                    query = event_from_rgb @ on_gpu(span['rgb_c2w'][offset])
                    scores = {}
                    images = views(query, rgb_k)
                    for label, prediction in images.items():
                        psnr, ssim = gray_metrics(prediction, target)
                        scores[label] = dict(psnr=float(psnr[0]), ssim=float(ssim[0]), **perceptual(prediction, target))
                    rows.append(dict(sequence=name, sources=[frames[o] for o in offsets], target=index,
                                     target_offset=offset, source_displacement_m=span['source_displacement_m'],
                                     scores=scores, **metadata))
                    if args.preview and len(rows) == 1:
                        panel = torch.cat([target[0], *(img[0] for img in images.values())], dim=-1)
                        if not cv2.imwrite(str(args.preview), panel.mul(255).round().byte().cpu().numpy()):
                            raise OSError(f'Cannot write {args.preview}')
        print(name, len(rows), 'scored target views', flush=True)
    if not rows:
        raise ValueError('No target views evaluated')
    metrics = {label: {metric: mean(row['scores'][label][metric] for row in rows) for metric in values}
               for label, values in rows[0]['scores'].items()}
    with args.weights.open('rb') as stream:
        weight_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(method=args.method, weights_sha256=weight_sha,
                camera_manifest_sha256=hashlib.sha256(args.cameras.read_bytes()).hexdigest(),
                metrics=metrics, results=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('epf', 'evggs'))
    for name in ('root', 'cameras', 'repository', 'weights', 'out'):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--sequences', nargs='+')
    parser.add_argument('--per-sequence', type=int)
    parser.add_argument('--preview', type=lambda s: Path(s).resolve())
    parser.add_argument('--geometry-controls', action='store_true',
                        help='Also isolate pose components, source depth and source depth scale')
    args = parser.parse_args()
    if args.method == 'epf' and args.assets is None:
        parser.error('EPF requires --assets')
    if args.geometry_controls and args.method != 'epf':
        parser.error('Geometry controls apply to EPF only')
    args.out.write_text(json.dumps(evaluate(args), indent=2, allow_nan=False) + '\n')
