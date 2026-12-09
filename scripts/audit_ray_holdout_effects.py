"""Describe fixed 504 holdout effects with the existing paired sequence resampling."""

import json
from pathlib import Path

import numpy as np

from audit_nvs_504 import digest, read
from audit_ray_heads import WORK
from audit_selected_nvs_holdouts import BOOTSTRAP, METRICS, MODES, score_pairs


def audit():
    archive = Path('results/ray_heads_1208')
    selection_path = archive / 'refine/refine_selection.json'
    selection = read(selection_path)
    layer_path = archive / 'holdout/scores.json'
    official = {'plane': read(layer_path)['arms']['plane']}
    inputs = {str(selection_path): digest(selection_path), str(layer_path): digest(layer_path)}
    for arm in ('gray', 'supervised'):
        assert arm in selection['ordered']
        result = archive / 'refine' / f'{arm}.holdout.json'
        official[arm] = read(result)['arms'][arm]
        inputs[str(result)] = digest(result)

    scores = {}
    for domain, count, scenes in (('dsec', 21, 1), ('eventscape', 463, 116)):
        models = {}
        for arm in official:
            path = WORK / f'{arm}_holdout' / f'val_test_{domain}.json'
            rows = read(path)
            inputs[str(path)] = digest(path)
            index = {(row['sequence'], tuple(row['sources']), row['target']): row for row in rows}
            assert len(index) == len(rows) == count
            models[arm] = index
        keys = sorted(models['plane'])
        groups = [key[0] for key in keys]
        assert len(set(groups)) == scenes
        assert all(index.keys() == models['plane'].keys() for index in models.values())
        report = {}
        for mode in MODES:
            arrays = {arm: np.array([[index[key][f'{mode}_{metric}'] for metric in METRICS] for key in keys])
                      for arm, index in models.items()}
            for arm, values in arrays.items():
                assert all(np.isclose(values[:, col].mean(), official[arm][domain]['scores'][mode][metric],
                                      rtol=0, atol=1e-9)
                           for col, metric in enumerate(METRICS)
                           if metric in official[arm][domain]['scores'][mode])
            report[mode] = {f'{model}_vs_{base}': score_pairs(arrays[base], arrays[model], groups,
                                                            clustered=scenes > 1)
                            for base, model in (('plane', 'gray'), ('plane', 'supervised'), ('gray', 'supervised'))}
        scores[domain] = report
    return {'scope': 'Post-selection fixed short holdout description, one training seed',
            'eventscape_resampling': {'unit': 'sequence', 'draws': BOOTSTRAP, 'seed': 1204},
            'dsec_resampling': 'One held-out sequence; only paired descriptive effects',
            'input_sha256': inputs, 'scores': scores}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
