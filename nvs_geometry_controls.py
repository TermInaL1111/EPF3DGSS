"""Depth, scale and relative-pose interventions for a frozen Gaussian head."""

import torch
import torch.nn.functional as F


def reference_controls(predicted, reference_pose, reference_depth):
    """Use source-only references to isolate depth shape, depth scale and pose."""
    baseline_depth = predicted['source_depth'].float()
    common = (torch.isfinite(reference_depth) & (reference_depth > 0) &
              torch.isfinite(baseline_depth) & (baseline_depth > 0))
    scale = baseline_depth.new_ones(baseline_depth.shape[:2])
    for batch, frame in common.any(dim=(-2,-1)).nonzero().tolist():
        mask = common[batch,frame]
        scale[batch,frame] = (reference_depth[batch,frame][mask] /
                              baseline_depth[batch,frame][mask]).median()

    def scale_depth(_tokens, coarse_depth, _confidence):
        h,w = baseline_depth.shape[-2:]
        depth = F.interpolate(coarse_depth, size=(h,w), mode='bilinear', align_corners=False)
        return depth * scale.reshape(-1,1,1,1)

    fitted = predicted['fitted_c2w']
    prediction_pose = torch.linalg.solve(fitted[:,:1], fitted).clone()
    prediction_pose[..., :3, 3] *= predicted['metric_scale']
    rotation_only = prediction_pose.clone()
    rotation_only[..., :3,:3] = reference_pose[..., :3,:3]
    translation_only = prediction_pose.clone()
    translation_only[..., :3,3] = reference_pose[..., :3,3]
    variants = {
        'rotation': (rotation_only, {}),
        'translation': (translation_only, {}),
        'depth_scale': (prediction_pose, {'depth_refinement':scale_depth}),
        'depth': (prediction_pose, {'reference_metric_depth':reference_depth}),
        'reference_depth_scale': (reference_pose, {'depth_refinement':scale_depth}),
        'reference_depth': (reference_pose, {'reference_metric_depth':reference_depth}),
    }
    metadata = dict(source_depth_support=common.float().mean(dim=(-2,-1))[0].tolist(),
                    source_depth_scale=scale[0].tolist(),
                    predicted_baseline_m=float(prediction_pose[0,1,:3,3].norm()),
                    reference_baseline_m=float(reference_pose[0,1,:3,3].norm()))
    return variants, metadata
