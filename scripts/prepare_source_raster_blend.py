"""Combine two matching source color readouts without changing other tensors."""

import argparse
import json
from pathlib import Path

import torch

from select_geometry_interpolation import digest
from summarize_source_raster_color import HEAD, PREFIX


def prepare(query_path, aligned_path, path, fraction):
    query = torch.load(query_path, map_location='cpu', weights_only=True)
    donor = torch.load(aligned_path, map_location='cpu', weights_only=True)
    shared = ('step', 'head', 'geometry', 'f3', 'weights_sha256')
    if (query['head'] != HEAD or any(query.get(key) != donor.get(key) for key in shared)
            or query.get('source_raster_blend') or donor.get('source_raster_blend')):
        raise ValueError('A blend requires checkpoints from the same training step and source head')
    left, right = query['model'], donor['model']
    keys = {key for key in left if key.startswith(PREFIX)}
    if (len(keys) != 6 or left.keys() != right.keys()
            or any(not torch.equal(left[key], right[key]) for key in left.keys() - keys)):
        raise ValueError('The source color checkpoints differ outside their source readouts')
    state = {key.removeprefix(PREFIX): right[key] for key in sorted(keys)}
    weight_hashes = dict(query=digest(query_path), aligned=digest(aligned_path))
    blend = dict(state=state, fraction=fraction, input_sha256=weight_hashes)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(query, source_raster_blend=blend)
    if path.exists():
        archived = torch.load(path, map_location='cpu', weights_only=True)
        archived_blend = archived.pop('source_raster_blend')
        archived_state = archived_blend.pop('state')
        archived_model = archived.pop('model')
        if (archived != {key: value for key, value in query.items() if key != 'model'}
                or archived_model.keys() != left.keys()
                or any(not torch.equal(archived_model[key], value) for key, value in left.items())
                or archived_blend != dict(fraction=fraction, input_sha256=weight_hashes)
                or archived_state.keys() != state.keys()
                or any(not torch.equal(archived_state[key], value) for key, value in state.items())):
            raise ValueError('The previously written blend checkpoint differs')
    else:
        temporary = path.with_suffix('.tmp')
        torch.save(expected, temporary)
        temporary.replace(path)
    return dict(step=query['step'], fraction=fraction, input_sha256=weight_hashes, saved_sha256=digest(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fraction', type=float, choices=(0., .25, .5, 1.))
    for name in ('query', 'aligned', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.query, args.aligned, args.output, args.fraction), indent=2))
