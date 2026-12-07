"""Paired Gaussian rendering with only the recurrent DVLT feature inputs replaced."""
import torch
import torch.nn.functional as F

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
    if donor.qk_adapter is not None and model.qk_adapter is None:
        steps = options['steps']
        taps = [round(steps * fraction / 4) for fraction in (1, 2, 3, 4)]
        real_events = bool(voxel.any())
        expected = [tap > steps // 2 and real_events for tap in taps]
        if [delta > 0 for delta in feature_delta] != expected:
            raise ValueError('Q/K should change only the late taps of a real-event feature donor')
    elif not all(value > 0 for value in feature_delta):
        raise ValueError('Expected changes at all four projected DVLT taps')
    return swapped, dict(projected_tap_mean_abs_delta=feature_delta, **audit)


def resolution_feature_swap(model, baseline, voxel, field, options, width):
    """Resize the donor feature grid into the unchanged recipient geometry grid."""
    height = width * 3 // 4
    states = []
    model.geometry(voxel, field, steps=options['steps'], feature_states=states, image_size=(height, width))
    feature_delta = []
    first_patch = model.backbone.patch_start_idx

    def replace(projected, _):
        updates = []
        for original, state in zip(projected, states, strict=True):
            native = state[:, first_patch:].transpose(1, 2).reshape(state.shape[0], -1, height // 14, width // 14)
            replacement = F.interpolate(model.geometry_features(native), original.shape[-2:],
                                        mode='bilinear', align_corners=False)
            feature_delta.append(float((original.float() - replacement.float()).abs().mean()))
            updates.append(replacement)
        return updates

    swapped = model(voxel, field, **options, return_geometry=True, gaussian_features=replace)
    audit = audit_frozen_geometry(baseline, swapped)
    if not all(value > 0 for value in feature_delta):
        raise ValueError('The resolution intervention must change each projected tap')
    return swapped, dict(feature_image_size=[height, width], projected_tap_mean_abs_delta=feature_delta, **audit)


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
