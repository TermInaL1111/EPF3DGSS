"""Verify predictions against saved target rasters before publishing the paired ray holdout."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from archive_nvs_504 import copy_run, write_json
from audit_nvs_504 import read, digest, index, RESULTS
from audit_nvs_holdout_rasters import audit
from audit_ray_heads import WORK


def archive(work, output):
    validation = read(RESULTS/'ray_heads_1208/layers/validation.json')
    assert validation == read(work/'layers.json')
    reports = {}
    for candidate in ('surface', 'plane'):
        assert validation[candidate]['selected']
        report = audit(work,work,'control',candidate,in_place=True)
        assert report == read(work/f'{candidate}.holdout.json')
        for name, arm in report['arms'].items():
            assert arm['weight_sha256'] == validation[name]['sha256']
            if name in reports:
                assert reports[name] == arm
            reports[name] = arm
    for domain,n in [('dsec',21),('eventscape',463)]:
        fixed = index(read(RESULTS/f'external_nvs/epf_pixel_centers_{domain}.json'),n)
        queries = {}
        for name in reports:
            rows = index(read(work/f'{name}_holdout/val_test_{domain}.json'),n)
            assert rows.keys()==fixed.keys()
            for key,row in rows.items():
                identity = row['sources'],row['target']
                assert queries.setdefault(key,identity)==identity
    assert not output.exists()
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'holdout'
        stage.mkdir()
        write_json(stage/'scores.json', dict(selected_on_validation='plane',arms=reports))
        for arm in reports:
            copy_run(stage, f'{arm}_holdout',work)
            if arm != 'control':
                shutil.copyfile(work/f'{arm}.holdout.json',stage/f'{arm}.holdout.json')
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        (stage/'archive.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(stage)}\n' for p in files))
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--output',type=Path,default=RESULTS/'ray_heads_1208/holdout')
    args = parser.parse_args()
    archive(args.work,args.output)
