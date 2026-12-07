"""Archive audited NVS scores, run configurations and matched render previews."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from audit_nvs_504 import ARMS, ROOT, audit, digest, page, scratch


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def copy_run(stage, name, root=ROOT, input_suffix='.sha256'):
    source = root / name
    target = stage / name
    target.mkdir()
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        if path.name == 'train.jsonl':
            with path.open('rb') as input_stream, (target / 'train.jsonl.gz').open('wb') as compressed:
                with gzip.GzipFile(filename='', mode='wb', fileobj=compressed, mtime=0) as output_stream:
                    shutil.copyfileobj(input_stream, output_stream)
        elif path.suffix in ('.png', '.json'):
            shutil.copyfile(path, target / path.name)
    inputs = source.with_suffix(input_suffix)
    if inputs.is_file():
        shutil.copyfile(inputs, target / 'inputs.sha256')


def archive(output, smoke):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f'Choose an unused archive path: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging) / 'archive'
        stage.mkdir()
        write_json(stage / 'validation.json', {a: audit(a, smoke) for a in ARMS})
        runs = [f'{a}_{phase}' for a in ARMS for phase in ('smoke', 'replay')]
        if not smoke:
            write_json(stage / 'page13.json', page())
            write_json(stage / 'scratch.json', scratch(holdout=True))
            runs += [f'{a}_{phase}' for a in ARMS for phase in ('train', 'base224', 'base504')]
            runs += ['short_test224', 'short_test', 'scratch224', 'scratch504',
                     'visibility_scratch224', 'visibility_scratch504', 'pairs224', 'pairs504']
        for name in runs:
            copy_run(stage, name)
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        (stage / 'archive.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(stage)}\n' for p in files))
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    archive(args.output, args.smoke)
