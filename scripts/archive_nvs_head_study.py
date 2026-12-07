"""Archive completed Gaussian head comparisons and their same-window previews."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from archive_nvs_504 import copy_run, write_json
from audit_nvs_504 import digest, read
from audit_nvs_pixel_attributes import WORK, audit


def archive(candidate, output):
    smoke_name = 'smoke_audit' if candidate == 'pixel' else 'sparse_smoke_audit'
    validation_name = 'validation_audit' if candidate == 'pixel' else 'sparse_validation_audit'
    holdout_name = 'holdout_audit' if candidate == 'pixel' else 'sparse_holdout_audit'
    smoke_path, validation_path, holdout_path = (
        WORK / f'{name}.json' for name in (smoke_name, validation_name, holdout_name)
    )
    smoke = audit('smoke', candidate)
    assert all(smoke[arm]['sha256'] == read(smoke_path)[arm]['sha256'] for arm in ('control', candidate))
    validation = audit('train', candidate)
    assert validation == read(validation_path)
    reports = {'smoke': smoke, 'validation': validation}
    phases = ['smoke', 'replay', 'train']
    if validation['selected']:
        reports['holdout'] = audit('holdout', candidate)
        assert reports['holdout'] == read(holdout_path)
        phases.append('holdout')
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f'Choose an unused archive path: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'archive'
        stage.mkdir()
        for name, report in reports.items():
            write_json(stage / f'{name}.json', report)
        for arm in ('appearance_control' if candidate == 'appearance' else 'control', candidate):
            for phase in phases:
                copy_run(stage, f'{arm}_{phase}', root=WORK, input_suffix='.inputs.sha256')
        files = sorted(path for path in stage.rglob('*') if path.is_file())
        (stage / 'archive.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(stage)}\n' for p in files))
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', choices=('pixel', 'sparse', 'appearance'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    archive(args.candidate, args.output)
