"""Trace real NVS packets through both Gaussian heads and check source reprojection."""

from contextlib import ExitStack, closing
import gzip
import json
import os
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F

from dsec_data import camera_matrix, resize_intrinsics
from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence, load_dsec_camera_splits
from event_dvlt import EventDVLT, load_scene_weights, render, voxelize
from eventscape_gaussian_data import NATIVE_K, load_camera_splits, open_gaussian_sequences
from image_metrics import gray_metrics

RUN = Path('/data/userwj/epf-runs')
ARCHIVE = Path('results/nvs_resolution_1207/final')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def data_schedule_audit():
    source_root = Path(os.environ['EPF_DSEC'])
    es_root = Path('/data/userwj/datasets/EventScape')
    dsec_dir = RUN / 'dsec_temporal_cameras'
    es_dir = RUN / 'eventscape_rgbd_cameras'
    dsec, eventscape = load_dsec_camera_splits(dsec_dir), load_camera_splits(es_dir)
    expected = {}
    with ExitStack() as stack:
        es = open_gaussian_sequences(es_root, {split:eventscape[split] for split in ('train','val')},
                                     stack, target_offset=4)
        for split in ('train','val'):
            windows = []
            for sequence, cameras in dsec[split].items():
                try:
                    data = DSECTemporalGaussianSequence(source_root,sequence,cameras,target_offset=4)
                except ValueError:
                    continue
                with closing(data):
                    assert data.source_offsets == (0,2) and data.target_offset == 4 and data.window_us == 50000
                    windows.extend((sequence,i) for i in data.indices)
            for sequence in eventscape[split]:
                if sequence not in es:
                    continue
                source = es[sequence]
                assert source.source_offsets == (0,2) and source.target_offset == 4
                windows.extend((sequence,i) for i in source.indices)
            expected[split] = windows
    train,val = expected['train'], expected['val']
    assert len(train)==4034 and len(train)==len(set(train))
    assert not ({seq for seq,_ in train} & {seq for seq,_ in val})
    val = [val[i] for i in np.linspace(0,len(val)-1,144,dtype=int)]
    order = []
    generator = torch.Generator().manual_seed(11)
    while len(order)<12000:
        order.extend(train[i] for i in torch.randperm(len(train),generator=generator).tolist())
    order = order[:12000]
    for arm in ('short_train','visibility_train','scratch224','scratch504'):
        with gzip.open(ARCHIVE/arm/'train.jsonl.gz','rt') as stream:
            actual = [json.loads(line) for line in stream]
        assert [row['step'] for row in actual] == list(range(1,12001))
        assert [(row['sequence'],row['frame']) for row in actual] == order
        scores = json.loads((ARCHIVE/arm/'val_012000.json').read_text())
        assert [(row['sequence'],row['frame']) for row in scores] == val
    manifests = {directory.name: {split:sha256((directory/f'{split}.json').read_bytes()).hexdigest()
                                  for split in ('train','val','test')} for directory in (dsec_dir, es_dir)}
    return dict(train_windows=len(train), validation_windows=len(val), steps_compared=len(order), seed=11, dsec_window_us=50000,
                manifests_sha256=manifests)


@torch.inference_mode()
def trace(model, source, frame, native_k, width, reference):
    height = width * 3 // 4
    packets = [source.packet(i,frame) for i in (0,1)]
    voxel = torch.stack([voxelize(packet) for packet in packets])[None].cuda().half().float()
    field = voxel.new_zeros((1,2,32,96,128))
    detail = voxel.new_zeros((1,2,32,240,320))
    _, adapter_k, source_pose, query, query_k, target = source.supervision(frame)
    resize_k = np.stack([resize_intrinsics(k,(224,168),(width,height)) for k in adapter_k])
    native, native_wh = native_k
    expected_k = resize_intrinsics(native,native_wh,(width,height))
    np.testing.assert_allclose(resize_k, np.broadcast_to(expected_k,resize_k.shape), atol=1e-6)
    points, patch_shapes, refine_shapes = [], [], []

    def inspect_head(_, inputs):
        patches, _, xyz, valid = inputs[:4]
        patch_shapes.extend(p.shape[-2:] for p in patches)
        assert valid.all()
        points.append(xyz[0].reshape(2,480,640,3)[:,::17,::19].clone())

    def inspect_refine(_, values):
        refine_shapes.append(values[0].shape[-2:])

    hooks = [model.gs_head.register_forward_pre_hook(inspect_head),
             *(layer.register_forward_pre_hook(inspect_refine) for layer in model.gs_head.refine)]
    try:
        def gpu(value):
            return torch.as_tensor(value, dtype=torch.float32, device='cuda')
        source_cameras = (gpu(resize_k)[None], gpu(source_pose)[None] if reference else None)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cloud = model(voxel,field,detail_field=detail,steps=16,
                          source_cameras=source_cameras,image_size=(height,width),return_geometry=True)
    finally:
        for hook in hooks:
            hook.remove()
    ph,pw = height//14,width//14
    assert patch_shapes == [(ph,pw)]*4
    assert refine_shapes == [((ph+1)//2,(pw+1)//2),(ph,pw),(ph*2,pw*2),(ph*4,pw*4)]
    raster_k = gpu(resize_intrinsics(native,native_wh,(640,480))).double()
    pose = torch.eye(4, device='cuda').repeat(2,1,1)
    pose[1,:3,:3] = cloud['rotation'][0]
    pose[1,:3,3] = cloud['translation'][0]
    recovered = (points[0].double() - pose[:,None,None,:3,3]) @ pose[:,None,:3,:3].double()
    pixel = recovered @ raster_k.T
    y,x = torch.meshgrid(torch.arange(0,480,17,device='cuda'),torch.arange(0,640,19,device='cuda'),indexing='ij')
    max_error = float((pixel[...,:2]/pixel[...,2:] - torch.stack((x,y),-1)).abs().max())
    assert max_error < .02, max_error
    raw_depth = cloud['raw_geometry']['depth'][0].float().permute(0,3,1,2)
    lifted = F.interpolate(raw_depth,(480,640),mode='bilinear',align_corners=False)[:,0]
    torch.testing.assert_close(cloud['source_depth'][0],lifted*cloud['metric_scale'])
    target_raster = gpu(query_k).clone()
    if reference:
        target_raster[:2,2] += .5
    output = render(cloud,gpu(query)[None],target_raster[None])
    psnr,ssim = gray_metrics(output,gpu(target)[None]/255)
    return dict(event_counts=[packet.shape[1] for packet in packets], patch=patch_shapes[0],
                pyramid=refine_shapes,max_source_reprojection_px=max_error,gaussians=int(cloud['gaussian_count'][0]),
                psnr=float(psnr[0]),ssim=float(ssim[0]))


def run():
    root = RUN / 'nvs_504_1207'
    cases = {
        'short_224': RUN / 'source_view_supervision/rgb_teacher_12000/latest.pt',
        'short_504': root / 'short_train/step_012000.pt',
        'visibility_224': RUN / 'visibility_fusion/visibility/step_012000.pt',
        'visibility_504': root / 'visibility_train/step_012000.pt',
    }
    names = ('zurich_city_01_a','Town05/sequence_102')
    cameras = load_dsec_camera_splits(RUN/'dsec_temporal_cameras')['val']
    es_cameras = load_camera_splits(RUN/'eventscape_rgbd_cameras')['val']
    with ExitStack() as stack:
        dsec = stack.enter_context(closing(DSECTemporalGaussianSequence(
            Path(os.environ['EPF_DSEC']),names[0],cameras[names[0]],target_offset=4)))
        es = open_gaussian_sequences(Path('/data/userwj/datasets/EventScape'),
                                    {'val': {names[1]:es_cameras[names[1]]}},stack,target_offset=4)[names[1]]
        sources = [(dsec,2,(camera_matrix(dsec.calib['intrinsics']['camRect0']['camera_matrix']),(640,480))),
                   (es,1,(NATIVE_K,(512,256)))]
        result = {}
        for arm, weights in cases.items():
            model = EventDVLT(Path(os.environ['EPF_ASSETS'])).cuda().eval()
            checkpoint = load(weights)
            steps,use_f3 = load_scene_weights(model,checkpoint)
            assert steps == 16 and not use_f3
            width = checkpoint.get('image_size',224)
            result[arm] = {name:trace(model,source,frame,k,width,arm.startswith('short'))
                           for name,(source,frame,k) in zip(names,sources,strict=True)}
            del model
        return result


if __name__ == '__main__':
    forward = run()
    refs = {'short_224':('short_base224',0), 'short_504':('short_train',12000),
            'visibility_224':('visibility_base224',0), 'visibility_504':('visibility_train',12000)}
    for arm,(folder,step) in refs.items():
        rows = {(row['sequence'],row['frame']):row for row in
                json.loads((ARCHIVE/folder/f'val_{step:06d}.json').read_text())}
        for name,frame in [('zurich_city_01_a',2),('Town05/sequence_102',1)]:
            error = forward[arm][name]['psnr'] - rows[name,frame]['matched_psnr']
            assert abs(error) < .002, (arm,name,error)
            forward[arm][name]['archived_psnr_replay_error_db'] = error
    print(json.dumps(dict(data=data_schedule_audit(),forward=forward),indent=2,allow_nan=False))
