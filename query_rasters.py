"""Losslessly retain the grayscale rasters passed to NVS metrics."""

from hashlib import file_digest

import numpy as np


def write_query_rasters(directory, name, images):
    path = directory / f'{name}.npz'
    arrays = {key: tensor[0].detach().float().cpu().numpy() for key, tensor in images.items()}
    if len({array.shape for array in arrays.values()}) != 1:
        raise ValueError(f'Inconsistent metric raster shapes for {name}')
    with path.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    with path.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    return {'file': path.relative_to(directory.parent).as_posix(), 'sha256': digest}
