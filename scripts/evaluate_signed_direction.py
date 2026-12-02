"""Compare signed and sign-ambiguous translation supervision on held-out DSEC drives."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dsec_metric_readout import DirectionReadout
from dvlt.metric.pose import calculate_auc, compare_translation_by_angle, rotation_angle


@torch.no_grad()
def score(direction, reference, rotations):
    signed = torch.rad2deg(compare_translation_by_angle(reference,direction))
    return dict(signed_median_deg=float(signed.quantile(.5)), signed_mean_deg=float(signed.mean()),
                reversed_count=int((signed>90).sum()),
                auc20=float(calculate_auc(rotations,torch.minimum(signed,180-signed),20)),
                signed_deg=signed.tolist())


def fit(features, targets, visible, steps, signed):
    torch.manual_seed(17)
    model=DirectionReadout('adaptive',features.shape[-1])
    model.input_mean.copy_(features.mean(0))
    model.input_std.copy_(features.std(0,unbiased=False).clamp_min(.03))
    generator=torch.Generator().manual_seed(17)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps)
    for _ in range(steps):
        indices=torch.randint(len(features),(32,),generator=generator)
        cosine=(model(features[indices])*targets[indices]).sum(-1)
        support=visible[indices]
        loss=((1-(cosine if signed else cosine.abs()))*support).sum()/support.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    return model.eval()


def study(cache, manifest, steps):
    cache_bytes = cache.read_bytes()
    manifest_bytes = manifest.read_bytes()
    data = json.loads(cache_bytes)
    pairs_sha256 = sha256(manifest_bytes).hexdigest()
    if pairs_sha256 != data['pairs_sha256']:
        raise ValueError('Camera manifest hash disagrees with the feature cache')
    records = json.loads(manifest_bytes)
    references={(row['sequence'],*row['frames']):row['event_c2w'][1] for row in records['pairs']}
    rows=data['rows']
    keys=[(row['sequence'],*row['frames']) for row in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=references.keys():
        raise ValueError('Expected exact pairing of frozen features and training labels')
    features=torch.tensor([row['features'] for row in rows])
    pose=torch.tensor([references[key] for key in keys])
    translation=torch.tensor([row['reference_translation_m'] for row in rows])
    if not torch.allclose(translation,pose[:,:3,3],atol=1e-5,rtol=1e-5):
        raise ValueError('Reference translation disagrees with the camera manifest')
    valid=translation.norm(dim=-1) > .01
    truth=F.normalize(translation,dim=-1)
    rot=rotation_angle(pose[:,:3,:3],features[:,5:14].reshape(-1,3,3))
    drives=sorted({sequence.rsplit('_',1)[0] for sequence,*_ in keys})
    report={}
    for drive in drives:
        test=torch.tensor([sequence.rsplit('_',1)[0]==drive for sequence,*_ in keys])
        train=~test
        eligible=test & valid
        if not eligible.any():
            raise ValueError(f'{drive}: no moving validation windows')
        candidates={label:fit(features[train],truth[train],valid[train],steps,label=='signed')
                    for label in ('unsigned','signed')}
        results={'original':score(features[eligible,2:5],truth[eligible],rot[eligible])}
        with torch.no_grad():
            for label, model in candidates.items():
                results[label]=score(model(features[eligible]),truth[eligible],rot[eligible])
        report[drive]=dict(pairs=int(eligible.sum()), training=int(train.sum()), metrics=results,
                           frame_pairs=[key for key, keep in zip(keys,eligible,strict=True) if keep])
    return dict(geometry_sha256=data['weights_sha256'], steps=steps,
                pairs_sha256=pairs_sha256, features_sha256=sha256(cache_bytes).hexdigest(),
                angle='signed translation in source-camera coordinates; DVLT unsigned AUC',
                cohorts='leave one drive out from the five DSEC readout drives',folds=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','manifest','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--steps',type=int,default=2000)
    args=parser.parse_args()
    data=study(args.cache,args.manifest,args.steps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write('\n')
