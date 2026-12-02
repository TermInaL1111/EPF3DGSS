"""Precompute E2VID on the source packets of the registered appearance diagnostic."""

import argparse
from contextlib import ExitStack, closing
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from dsec_temporal_gaussian_data import DSECTemporalGaussianSequence
from e2vid_source_intensity import E2VIDSourceIntensity
from eventscape_gaussian_data import EventScapeArchive, EventScapeGaussianSequence


def compute(args):
    saved = json.loads(args.cohort.read_text())['results']
    dsec = json.loads((args.dsec_cameras / 'test.json').read_text())['sequences']
    es = json.loads((args.eventscape_cameras / 'test.json').read_text())['sequences']
    network = E2VIDSourceIntensity(args.weights,'cuda' if torch.cuda.is_available() else 'cpu')
    images, identities = [], []
    with ExitStack() as stack:
        eventscape = stack.enter_context(closing(EventScapeArchive(args.eventscape / 'Town05_test.zip')))
        sequences = {}
        for domain, spec in saved.items():
            for sequence, frame in spec['source_windows']:
                if sequence not in sequences:
                    if domain == 'dsec':
                        dataset = stack.enter_context(closing(DSECTemporalGaussianSequence(
                            args.dsec, sequence, dsec[sequence]['cameras'], target_offset=4)))
                    else:
                        dataset = EventScapeGaussianSequence(eventscape, sequence, es[sequence], target_offset=4)
                    sequences[sequence] = dataset
                source = sequences[sequence]
                if frame not in source.indices:
                    raise ValueError(f'Source reconstruction is outside the locked cohort: {sequence}/{frame}')
                value = torch.stack([network(source.packet(view,frame)) for view in (0,1)])
                if not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite E2VID result at {sequence}/{frame}')
                images.append(value.cpu().numpy().astype(np.float16))
                identities.append([sequence,frame])
    with args.weights.open('rb') as stream:
        weights = file_digest(stream,'sha256').hexdigest()
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    record = dict(
        source='official E2VID lightweight', upstream_commit=commit, weights_sha256=weights,
        protocol='source packets only; three causal equal-duration updates per packet; reset per source',
        windows=identities,
    )
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(record), intensity=np.stack(images))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','cohort','dsec','dsec_cameras','eventscape','eventscape_cameras','output'):
        parser.add_argument(name,type=Path)
    compute(parser.parse_args())
