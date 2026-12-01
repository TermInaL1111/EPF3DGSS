"""Archive the ATE and provenance of a finished IncEventGS full-clip feasibility run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from review_inceventgs_archive import sim3_errors


def archive(clip, workspace, log):
    output = workspace / 'event_only'
    metadata = json.loads((clip/'export.json').read_text())
    settings = json.loads((output/'config.json').read_text())
    if Path(settings['data']['datadir']).resolve() != clip.resolve():
        raise ValueError('The clip does not belong to this workspace')
    if settings['use_gt_pose_to_opt'] or settings['mapping']['use_rgb_loss']:
        raise ValueError('This archive requires an event-only fit')
    text = log.read_text()
    elapsed = re.search(r'elapsed_seconds=([0-9.]+)',text)
    if '================ finished ================' not in text or not elapsed:
        raise ValueError('The run did not finish successfully')
    n = len(metadata['frame_ids'])
    tag = f'BA_f{n-1:03}_whole'
    names = {kind: output/'global_BA'/f'pose_file_{kind}_{tag}.txt' for kind in ('est','gt')}
    estimated = np.loadtxt(names['est'],ndmin=2).reshape(-1,3,4)
    reference = np.loadtxt(names['gt'],ndmin=2).reshape(-1,3,4)
    source = np.loadtxt(clip/'traj.txt',ndmin=2).reshape(n,4,4)
    if len(reference) != n-1 or estimated.shape != reference.shape or not np.allclose(reference,source[1:,:3,:]):
        raise ValueError('The archived trajectory does not match the exported reference frame suffix')
    errors, scale = sim3_errors(estimated[:,:,3],reference[:,:,3])
    return dict(sequence=metadata['sequence'],dataset=metadata['dataset'],
                frames=metadata['frame_ids'][1:],event_count=metadata['event_count'],
                event_span_seconds=metadata['seconds'],optimization_seconds=float(elapsed[1]),
                reference=metadata['reference'],protocol='full-clip event-only optimization; no held-out images',
                ate_m=float(np.sqrt(np.mean(errors**2))),scale=scale,errors_m=errors.tolist(),
                prediction=estimated.tolist(),ground_truth=reference.tolist(),
                hashes={path.name:sha256(path.read_bytes()).hexdigest()
                        for path in [*names.values(), output/'config.json', clip/'export.json',log]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('clip','workspace','log','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = archive(args.clip,args.workspace,args.log)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
