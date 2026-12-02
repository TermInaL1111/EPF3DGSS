"""Render depth panels for the 12.03 academic report from fixed DSEC frames."""
import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate

from dsec_data import DSECSequence
from evaluate_dsec_temporal_geometry import reference_depth, rgb_remap, teacher_input
from evaluate_eventscape_depth import depth_scores
from event_dvlt import EventDVLT, load_rgb, voxelize


def color(depth, limits):
    lo, hi = limits
    if not np.isfinite(depth).all() or not hi > lo:
        raise ValueError('Depth colors require finite values and a nonzero range')
    return cv2.applyColorMap(np.uint8(np.clip((depth-lo)/(hi-lo)*255, 0, 255)), cv2.COLORMAP_TURBO)


def event_panel(packet):
    x, y = np.rint(packet[:2]).astype(int)
    valid = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
    result = np.full((480, 640, 3), 248, np.uint8)
    result[y[valid], x[valid]] = np.where(packet[3, valid, None] > 0, (68, 80, 232), (220, 103, 51))
    return result


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def resize(depth):
    return interpolate(depth.permute(0, 1, 4, 2, 3)[0].float(), size=(480, 640),
                       mode='bilinear', align_corners=False)[:, 0]


@torch.inference_mode()
def render(args):
    if (len(args.frames) != 18 or args.frames[0] < 0 or args.frame not in args.frames
            or args.frames != sorted(set(args.frames))):
        raise ValueError('Expected 18 ordered frames including the displayed frame')
    args.out.mkdir(parents=True, exist_ok=True)
    student = EventDVLT(args.assets).cuda().eval()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    expected = {name for name, param in student.named_parameters() if param.requires_grad
                and not name.startswith(('gs_head.', 'geometry_features.', 'field_features.', 'event_adapter.'))
                and name != 'log_metric_scale'}
    if (state['config']['f3'] or state['step'] != 20000 or set(state['model']) != expected
            or args.sequence in state['config']['train']):
        raise ValueError('Expected the EventScape-trained zero-shot student')
    student.load_state_dict(state['model'], strict=False)
    with args.checkpoint.open('rb') as stream:
        weight_sha = file_digest(stream, 'sha256').hexdigest()
    with closing(DSECSequence(args.root, args.sequence, window_us=50000, monocular=True,
                              require_disparity=not args.unlabelled)) as source:
        packets = [source.packet(0, i) for i in args.frames]
        if any(packet.shape[1] == 0 for packet in packets):
            raise ValueError('Each selected view must contain real events')
        index = args.frames.index(args.frame)
        events = torch.stack([voxelize(packet) for packet in packets])[None].cuda()
        features = events.new_zeros((1, len(packets), 32, 96, 128))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, pos, _ = student.geometry(events, features, steps=16)
            estimate = resize(student.backbone._decode(tokens, 168, 224, 1, len(packets), pos)['depth'])[index]
        metadata = dict(sequence=args.sequence, frame=args.frame, views=args.frames,
                        frame_timestamp_us=int(source.times[args.frame]), event_window_ms=50,
                        recurrent_steps=16, student_sha256=weight_sha,
                        displayed_packet_events=packets[index].shape[1])
        if args.unlabelled:
            crop = estimate.cpu().numpy()[2:478, 5:635]
            limits = np.percentile(crop, (1, 99)).tolist()
            write(args.out / 'epf_paper_frame.png', color(crop, limits))
            write(args.out / 'events_paper_frame.png', event_panel(packets[index])[2:478, 5:635])
            metadata.update(color_limits=limits, crop=[5, 2, 635, 478], metric_ground_truth=False)
        else:
            grid, rgb_support = rgb_remap(source.calib)
            teacher = load_rgb(args.assets)
            teacher.inference_steps = 16
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = teacher.forward_inference(teacher_input(source, args.frames, grid))
            teacher_depth = resize(prediction['depth'])[index]
            reference = reference_depth(source, args.frame)
            truth = torch.from_numpy(reference).cuda()
            low = cv2.resize(rgb_support.astype(np.float32), (224, 168), interpolation=cv2.INTER_AREA)
            support = cv2.resize((low >= 1-1e-6).astype(np.float32), (640, 480), interpolation=cv2.INTER_LINEAR)
            valid = (truth >= .1) & (truth <= 50) & torch.from_numpy(support >= 1-1e-6).cuda()
            valid &= torch.isfinite(teacher_depth) & (teacher_depth > 0) & torch.isfinite(estimate) & (estimate > 0)
            limits = np.percentile(reference[valid.cpu().numpy()], (1, 99)).tolist()
            metadata.update(depth_metrics={}, color_limits_m=limits, scored_pixels=int(valid.sum()))
            for label, depth in (('teacher', teacher_depth), ('epf', estimate)):
                metrics = depth_scores(depth[valid], truth[valid])
                metadata['depth_metrics'][label] = metrics
                write(args.out / f'{label}.png', color((depth * metrics['scale']).cpu().numpy(), limits))
            target = color(reference, limits)
            target[~valid.cpu().numpy()] = (30, 37, 44)
            write(args.out / 'target.png', target)
            write(args.out / 'events.png', event_panel(packets[index]))
            bar = np.tile(np.linspace(0, 255, 320, dtype=np.uint8), (12, 1))
            write(args.out / 'scale.png', cv2.applyColorMap(bar, cv2.COLORMAP_TURBO))
    (args.out / 'depth.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'assets', 'checkpoint', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('sequence')
    parser.add_argument('frame', type=int)
    parser.add_argument('frames', type=int, nargs=18)
    parser.add_argument('--unlabelled', action='store_true')
    render(parser.parse_args())
