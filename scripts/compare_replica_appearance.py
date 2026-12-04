"""Recompute five-scene interventions and the room2 event ablation from individual views."""
from pathlib import Path
from statistics import fmean
import json


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    inc = read(root/'inceventgs_local/replica_official/five_scene_comparison.json')
    scenes = {}
    for name, entry in inc.items():
        folder = root/'replica_source_controls'/name
        base = read(folder/'results.json')
        arms = read(folder/'source_controls.json')
        assert len(arms['frames']) == entry['queries'] == 49
        assert arms['frames'] == [r['target_frame'] for r in base['rows']]
        baseline = fmean(r['log_affine_grayscale']['psnr'] for r in base['rows'])
        assert abs(baseline - entry['epf']['scores']['log_affine_grayscale']['psnr']) < .0001
        values = {}
        for arm, data in arms['controls'].items():
            assert len(data['rows']) == 49
            values[arm] = fmean(r['log_affine']['psnr'] for r in data['rows'])
        pose = values['reference_poses']
        gray = values['source_gray']
        both = values['reference_poses_and_gray']
        competitor = entry['inceventgs']['scores']['log_affine']['psnr']
        scenes[name] = dict(epf=baseline, inc=competitor, pose_only_gain=pose-baseline,
                            gray_only_gain=gray-baseline, interaction=both-pose-gray+baseline,
                            gray_after_pose=both-pose, gap_after_both=competitor-both)
    assert len(scenes) == 5
    folder = root/'replica_epf/adaptation_1204/color/test'
    runs = {(model,mode): read(folder/model/mode/'results.json')['rows']
            for model in ('original','selected') for mode in ('real','zero')}
    assert all([r['target_frame'] for r in rows] == [r['target_frame'] for r in runs['original','real']]
               for rows in runs.values())
    scores = {}
    for kind in ('direct_grayscale','log_affine_grayscale'):
        def delta(left, right):
            change = [a[kind]['psnr'] - b[kind]['psnr'] for a,b in zip(runs[left],runs[right],strict=True)]
            return dict(mean_db=fmean(change), wins=sum(v > 0 for v in change), queries=len(change))
        scores[kind] = dict(adaptation=delta(('selected','real'),('original','real')),
                            original_event_gain=delta(('original','real'),('original','zero')),
                            adapted_event_gain=delta(('selected','real'),('selected','zero')))
    return dict(scenes=scenes, means={k:fmean(r[k] for r in scenes.values()) for k in scenes['room2']},
                room2=scores)


if __name__ == '__main__':
    print(json.dumps(summarize(Path('results')), indent=2, allow_nan=False))
