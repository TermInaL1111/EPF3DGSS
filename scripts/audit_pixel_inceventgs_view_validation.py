"""Check that only the Gaussian source subset varies in the Zurich diagnostic."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from audit_nvs_504 import digest, read
from audit_nvs_pixel_attributes import WORK
from audit_pixel_inceventgs_pair import KEYS
from evaluate_inceventgs_pair import gaussian_view_indices


def audit(work, extended=False):
    groups = (27, 13, 4) if extended else (13, 7, 4)
    clips = ('dsec_zurich_city_01_c_2',) if extended else ('dsec_zurich_01_a_2', 'dsec_zurich_01_b_2')
    folder = 'inceventgs_view_validation_extended' if extended else 'inceventgs_view_validation'
    weight = digest(work/'pixel_train/step_012000.pt')
    scenes = {}
    for clip in clips:
        arms = {count: read(work/folder/str(count)/f'{clip}.json') for count in groups}
        common = arms[groups[0]]
        captured = common['fit_frames'][1:]
        assert len(captured) == groups[0]
        scenes[clip] = {}
        target = None
        for count, arm in arms.items():
            assert arm['epf_weights_sha256'] == weight
            assert all(arm[key] == common[key] for key in KEYS)
            assert arm['epf_gaussian_source_frames'] == [
                captured[i] for i in gaussian_view_indices(len(captured), count)]
            assert len(arm['results']) == len(common['results']) == 4
            for name in ('epf', 'epf_zero'):
                for field in ('source_pose_prediction', 'source_scale', 'source_rotation', 'source_translation'):
                    assert np.allclose(arm['metrics'][name][field],common['metrics'][name][field],rtol=1e-5,atol=1e-5)
            for a,b in zip(arm['results'],common['results'],strict=True):
                assert all(a[key] == b[key] for key in ('frame_id', 'relative_time_seconds', 'query_c2w'))
                assert a['scores']['epf']['query_in_model_frame'] == a['scores']['epf_zero']['query_in_model_frame']
                assert np.allclose(a['scores']['epf']['query_in_model_frame'],
                                   b['scores']['epf']['query_in_model_frame'],rtol=1e-5,atol=1e-5)
            path = Path(arm['float_renders']['path'])
            assert digest(path) == arm['float_renders']['sha256']
            with np.load(path,allow_pickle=False) as data:
                if target is None:
                    target = data['target']
                else:
                    assert np.array_equal(target,data['target'])
            scenes[clip][count] = {
                'source_frames':arm['epf_gaussian_source_frames'], 'event_count':arm['fit_event_count'],
                **{mode: {name: arm['metrics'][name]['metrics'][mode] for name in ('epf','epf_zero')}
                   for mode in ('direct','log_affine')},
                'slopes': {name:arm['metrics'][name]['brightness']['slope'] for name in ('epf','epf_zero')},
            }
    averages = {
        count: {mode: {name:fmean(scene[count][mode][name]['psnr'] for scene in scenes.values())
                       for name in ('epf','epf_zero')} for mode in ('direct','log_affine')} for count in groups}
    return dict(weight_sha256=weight, validation_scenes=scenes, mean_psnr=averages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--extended', action='store_true')
    options = parser.parse_args()
    print(json.dumps(audit(options.work, options.extended), indent=2, allow_nan=False))
