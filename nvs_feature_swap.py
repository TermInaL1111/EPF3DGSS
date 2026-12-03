"""Paired Gaussian rendering with only the recurrent DVLT feature inputs replaced."""
import torch

from event_dvlt import EventDVLT, load_scene_weights


def load_swap_model(assets, baseline, path, recurrence):
    donor = torch.load(path, map_location='cpu', weights_only=True)
    frozen = {
        key: tensor for key, tensor in baseline['model'].items()
        if key.startswith(('gs_head.', 'geometry_features.', 'field_features.')) or key == 'log_metric_scale'
    }
    if (baseline.get('head') != 'octree_pixel_visibility_only' or donor.get('head') != baseline['head']
            or not frozen or any(key not in donor['model'] or not torch.equal(tensor, donor['model'][key])
                                 for key, tensor in frozen.items())):
        raise ValueError('Feature swap requires identical visibility heads, projections and metric scale')
    refined = EventDVLT(assets).cuda().eval()
    if load_scene_weights(refined, donor) != recurrence:
        raise ValueError('Feature swap requires identical recurrence and event representation')
    return refined.requires_grad_(False)


def feature_swap(model, donor, baseline, voxel, field, options):
    states = []
    donor.geometry(voxel, field, steps=options['steps'], feature_states=states)
    feature_delta = []

    def replace(projected, patch_grid):
        updated = [model.geometry_features(patch_grid(state)) for state in states]
        for original, replacement in zip(projected, updated, strict=True):
            feature_delta.append(float((original.float() - replacement.float()).abs().mean()))
        return updated

    swapped = model(voxel, field, **options, return_geometry=True, gaussian_features=replace)
    audit = audit_frozen_geometry(baseline, swapped)
    if not all(value > 0 for value in feature_delta):
        raise ValueError('Expected changes at all four projected DVLT taps')
    return swapped, dict(projected_tap_mean_abs_delta=feature_delta, **audit)


def audit_frozen_geometry(baseline, swapped, *, preserve_centers=True):
    for key in ('source_depth', 'rotation', 'translation', 'metric_scale', 'fitted_c2w', 'fitted_intrinsics'):
        if not torch.equal(baseline[key], swapped[key]):
            raise ValueError(f'Feature swap changed {key}')
    if not torch.equal(baseline['raw_geometry']['depth_conf'], swapped['raw_geometry']['depth_conf']):
        raise ValueError('Feature swap changed depth confidence')
    centers = swapped['centers']
    if centers.shape != baseline['centers'].shape:
        raise ValueError('The intervention changed the Gaussian count')
    audit = dict(gaussian_count=centers.shape[1])
    if preserve_centers:
        if not torch.allclose(centers, baseline['centers'], atol=1e-4, rtol=1e-4):
            raise ValueError('The intervention changed the Gaussian centers')
        audit['centers_max_abs_delta_m'] = float((centers - baseline['centers']).abs().max())
    return audit
