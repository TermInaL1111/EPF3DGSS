"""Collect audited training, validation and qualified holdout for the span pair."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from archive_nvs_504 import copy_run, write_json
from audit_nvs_504 import digest, read
from audit_nvs_holdout_rasters import audit as raster_audit
from audit_nvs_pixel_span import ARMS, WORK, audit


def archive(work, output):
    smoke = audit('smoke', work)
    validation = audit('train', work)
    assert smoke == read(work/'smoke_audit.json')
    assert validation == read(work/'validation_audit.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)/'archive'
        stage.mkdir()
        write_json(stage/'smoke_audit.json', smoke)
        write_json(stage/'validation_audit.json', validation)
        phases = ['smoke', 'replay', 'train']
        if validation['selected']:
            write_json(stage/'holdout_audit.json', raster_audit(work, work, *ARMS, in_place=True))
            phases.append('holdout')
        for phase in phases:
            for arm in ARMS:
                copy_run(stage, f'{arm}_{phase}', root=work, input_suffix='.inputs.sha256')
        files = sorted(path for path in stage.rglob('*') if path.is_file())
        (stage/'archive.sha256').write_text(''.join(
            f'{digest(path)}  {path.relative_to(stage)}\n' for path in files))
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--work', type=Path, default=WORK)
    args = parser.parse_args()
    archive(args.work, args.output)
