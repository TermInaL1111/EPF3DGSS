"""Cache frozen EPF geometry and fit equal-step metric readout controls."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.nn import functional as F

from dsec_metric_readout import DirectionReadout, MetricReadout, metric_features


@torch.inference_mode()
def collect(args):
    from dsec_data import DSECSequence
    from dvlt.common.rays import rays_to_pose
    from evaluate_dsec_temporal_geometry import reference_depth
    from event_dvlt import EventDVLT, load_scene_weights, voxelize

    manifest = json.loads(args.pairs.read_text())
    expected = set(manifest['train_sequences'])
    if expected & (set(manifest['validation_sequences']) | set(manifest['strict_holdout_sequences'])):
        raise ValueError('Training and evaluation sequences overlap')
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    model = EventDVLT(args.assets).cuda().eval()
    steps, use_f3 = load_scene_weights(model, state)
    if use_f3:
        raise ValueError('Metric readout expects the frozen no-F³ EPF model')
    rows = []
    for name in manifest['train_sequences']:
        with closing(DSECSequence(args.root, name, window_us=manifest['event_window_us'], monocular=True)) as source:
            for pair in (row for row in manifest['pairs'] if row['sequence'] == name):
                frames = pair['frames']
                times = source.times[frames]
                if list(times) != pair['timestamps_us']:
                    raise ValueError(f'DSEC timestamps changed at {name}/{frames}')
                elapsed = torch.tensor([(int(times[1])-int(times[0]))*1e-6], device='cuda')
                voxel = torch.stack([voxelize(source.packet(0,i)) for i in frames])[None].cuda()
                field = voxel.new_zeros((1,2,32,96,128))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tokens, pos, _ = model.geometry(voxel, field, steps=steps)
                    raw = model.backbone._decode(tokens,168,224,1,2,pos)
                rays = raw['rays'].float()
                fitted,_ = rays_to_pose(rays,torch.ones_like(rays[...,0]),168,224,14)
                relative = torch.linalg.solve(fitted[:,:1],fitted)
                scale = model.log_metric_scale.exp()
                relative[..., :3,3] *= scale
                depth = F.interpolate(raw['depth'].reshape(2,1,168,224).float(), (480,640),
                                      mode='bilinear', align_corners=False)[:,0][None] * scale
                confidence = raw['depth_conf'].reshape(1,2,168,224).float()
                features = metric_features(voxel,depth,confidence,relative,elapsed)[0]
                if not torch.isfinite(features).all() or not torch.isfinite(relative).all():
                    raise ValueError(f'Non-finite metric features at {name}/{frames}')
                reference = torch.as_tensor(np.stack([reference_depth(source,i) for i in frames]),device='cuda')
                label_mask = torch.isfinite(reference)&(reference>=.1)&(reference<=manifest['depth_cap_m'])
                common = label_mask & torch.isfinite(depth[0]) & (depth[0]>0)
                depth_correction = [float((r[m]/d[m]).median().log()) if int(m.sum()) >= 16 else None
                                    for r,d,m in zip(reference,depth[0],common,strict=True)]
                truth_motion = torch.tensor(pair['event_c2w'][1],dtype=torch.float32,device='cuda')[:3,3]
                truth_length = truth_motion.norm()
                speed = (truth_length / elapsed[0]).clamp_min(.05)
                rows.append(dict(sequence=name,frames=frames,timestamps_us=pair['timestamps_us'],
                                 elapsed_seconds=float(elapsed[0]),target_speed_m_per_s=float(speed),
                                 reference_translation_m=truth_motion.tolist(),
                                 predicted_translation_m=relative[0,1,:3,3].tolist(),
                                 labelled_pixels=label_mask.sum(dim=(-2,-1)).tolist(),
                                 scored_pixels=common.sum(dim=(-2,-1)).tolist(),
                                 features=features.tolist(),
                                 target=[float(speed.log()),*depth_correction]))
        print(name,len(rows),'accumulated metric pairs',flush=True)
    report = dict(weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),
                  pairs_sha256=sha256(args.pairs.read_bytes()).hexdigest(),
                  steps=steps, event_window_us=manifest['event_window_us'],
                  train_sequences=manifest['train_sequences'], rows=rows)
    temporary = args.out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,allow_nan=False,separators=(',', ':'))+'\n')
    temporary.replace(args.out)


def train(args):
    data = json.loads(args.cache.read_text())
    rows = data['rows']
    features = torch.tensor([row['features'] for row in rows])
    targets = torch.tensor([[float('nan') if v is None else v for v in row['target']] for row in rows])
    valid = targets.isfinite()
    targets = targets.nan_to_num()
    if not bool(valid.any(dim=0).all()) or not bool(features.isfinite().all()):
        raise ValueError('Incomplete training feature or target support')
    torch.manual_seed(args.seed)
    direction_only = args.mode in ('anchor','adaptive')
    if direction_only:
        model = DirectionReadout(args.mode,features.shape[1])
        translation = torch.tensor([row['reference_translation_m'] for row in rows])
        moving = translation.norm(dim=-1) > .01
        direction = F.normalize(translation,dim=-1)
        if not bool(moving.any()):
            raise ValueError('Direction supervision needs nonzero reference displacements')
    else:
        model = MetricReadout(args.mode,features.shape[1])
    model.input_mean.copy_(features.mean(dim=0))
    model.input_std.copy_(features.std(dim=0,unbiased=False).clamp_min(.03))
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    reports = []
    for step in range(1,args.steps+1):
        index = torch.randint(len(rows),(32,),generator=generator)
        prediction = model(features[index])
        if direction_only:
            sample_valid = moving[index]
            cosine_error = 1-(prediction*direction[index]).sum(dim=-1)
            loss = (cosine_error*sample_valid).sum()/sample_valid.sum().clamp_min(1)
            metrics = dict(direction_loss=float(loss.detach()))
        else:
            per_sample = F.smooth_l1_loss(prediction,targets[index],reduction='none',beta=.25)
            sample_valid = valid[index]
            speed_loss = per_sample[:,0].mean()
            depth_loss = (per_sample[:,1:]*sample_valid[:,1:]).sum()/sample_valid[:,1:].sum().clamp_min(1)
            loss = speed_loss + depth_loss
            metrics = dict(speed_loss=float(speed_loss.detach()),depth_loss=float(depth_loss.detach()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        reports.append(dict(step=step,indices=index.tolist(),gradient_norm=float(norm),**metrics))
    state = dict(model=model.state_dict(),mode=args.mode,seed=args.seed,steps=args.steps,
                 geometry_weights_sha256=data['weights_sha256'],data_sha256=sha256(args.cache.read_bytes()).hexdigest())
    temporary = args.out.with_suffix('.pt.tmp')
    torch.save(state,temporary)
    temporary.replace(args.out)
    args.out.with_suffix('.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in reports))
    print('steps',args.steps,'training pairs',len(rows),
          {metric:fmean(r[metric] for r in reports[-20:]) for metric in metrics},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    cache = commands.add_parser('collect')
    for name in ('root','assets','pairs','weights','out'):
        cache.add_argument(name,type=Path)
    fit = commands.add_parser('fit')
    for name in ('cache','out'):
        fit.add_argument(name,type=Path)
    fit.add_argument('--mode',choices=('scale','constant','conditioned','anchor','adaptive'),required=True)
    fit.add_argument('--steps',type=int,default=2000)
    fit.add_argument('--seed',type=int,default=17)
    args = parser.parse_args()
    if args.command == 'collect':
        collect(args)
    elif args.steps > 0:
        train(args)
    else:
        parser.error('Expected a positive step budget')
