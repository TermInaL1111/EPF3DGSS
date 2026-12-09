"""Archive the completed 224/504 comparison after validation and any eligible holdout."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from archive_nvs_504 import copy_run, write_json
from audit_nvs_504 import digest, read
from audit_nvs_holdout_rasters import audit as raster_audit, verify_rasters
from audit_ray_heads import WORK
from audit_ray_resolution import ARMS, LOW, audit, short_queries
from summarize_depth_gauge import frames


def matched_holdout_targets(arm):
    low, high = (root / f'{arm}_holdout' for root in (LOW, WORK))
    for domain, count, shape in (('dsec', 21, (480, 640)), ('eventscape', 463, (256, 512))):
        name = f'val_test_{domain}.json'
        a, b = (short_queries(path, name, count) for path in (low, high))
        assert a[1] == b[1]
        for key in a[0]:
            hashes = []
            for path, rows in ((low, a[0]), (high, b[0])):
                row = rows[key]
                metrics = {mode: {'psnr': row[f'{mode}_psnr']} for mode in ('matched', 'zero')}
                hashes.append(verify_rasters(path, row, metrics, shape))
            assert hashes[0] == hashes[1], (arm, key)
    a, b = (index_wide(path / 'thun.json') for path in (low, high))
    assert a.keys() == b.keys() and len(a) == 12
    for key in a:
        assert verify_rasters(low, a[key], a[key]['scores'], (480, 640)) == verify_rasters(
            high, b[key], b[key]['scores'], (480, 640)), (arm, key)


def index_wide(path):
    rows = read(path)['results']
    result = {frames(row): row for row in rows}
    assert len(rows) == len(result)
    return result


def archive(output):
    validation = audit()
    assert validation == read(LOW / 'validation.json')
    selected = [name for name in ARMS if validation[name]['selected224']]
    holdouts = {}
    for arm in selected:
        reference = validation[arm]['reference224']
        summary = raster_audit(LOW, LOW, reference, arm, in_place=True)
        assert summary == read(LOW / f'{arm}.holdout.json')
        for name, row in summary['arms'].items():
            assert row['weight_sha256'] == validation[name]['224']['sha256']
            assert holdouts.setdefault(name, row) == row
    for arm in holdouts:
        matched_holdout_targets(arm)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'archive'
        stage.mkdir()
        write_json(stage / 'validation.json', validation)
        for arm in ARMS:
            shutil.copyfile(LOW / f'{arm}.inputs.sha256', stage / f'{arm}.inputs.sha256')
            for phase in ('smoke', 'reload', 'train'):
                copy_run(stage, f'{arm}_{phase}', LOW)
        if holdouts:
            write_json(stage / 'holdout.json', {'selected_on_validation': selected, 'arms': holdouts})
            for arm in holdouts:
                copy_run(stage, f'{arm}_holdout', LOW)
        files = sorted(path for path in stage.rglob('*') if path.is_file())
        (stage / 'archive.sha256').write_text(
            ''.join(f'{digest(path)}  {path.relative_to(stage)}\n' for path in files))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    archive(args.output)
