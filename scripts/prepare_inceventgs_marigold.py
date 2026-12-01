"""Materialize the authors' Marigold snapshot from the tar's regular blobs."""

import argparse
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path, PurePosixPath
import re
from tarfile import open as open_tar
from tempfile import TemporaryDirectory


def prepare(archive, prior, output):
    output.parent.mkdir(parents=True,exist_ok=True)
    with open_tar(archive,'r:') as tar, TemporaryDirectory(dir=output.parent) as tmp:
        files = tar.getmembers()
        paths = {PurePosixPath(item.name):item for item in files}
        if len(paths)!=len(files):
            raise ValueError('Repeated name in the author archive')
        roots = {path.parent for path,item in paths.items() if path.name=='model_index.json' and item.issym()}
        if len(roots)!=1:
            raise ValueError('Expected one model snapshot')
        root = roots.pop()
        blobs = root.parent.parent/'blobs'
        stage = Path(tmp)/'snapshot'
        checks = {}
        for path,item in paths.items():
            if path==root or not path.is_relative_to(root) or item.isdir():
                continue
            relative = path.relative_to(root)
            blob = PurePosixPath(item.linkname).name
            if not item.issym() or '..' in relative.parts or not re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}',blob):
                raise ValueError(f'Unexpected member {relative}')
            member = paths[blobs/blob]
            if not member.isfile():
                raise ValueError('A snapshot blob must be a regular file')
            dest = stage/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            digest = sha256()
            object_id = sha256() if len(blob)==64 else sha1(f'blob {member.size}\0'.encode(),usedforsecurity=False)
            with tar.extractfile(member) as source, dest.open('wb') as sink:
                while block := source.read(4*1024*1024):
                    sink.write(block)
                    digest.update(block)
                    object_id.update(block)
            if object_id.hexdigest()!=blob:
                raise ValueError(f'Snapshot object ID failed for {relative}')
            previous = prior/relative
            earlier = None
            if previous.is_file():
                with previous.open('rb') as stream:
                    earlier = file_digest(stream,'sha256').hexdigest()
            checks[relative.as_posix()] = dict(sha256=digest.hexdigest(), bytes=member.size,
                                              equals_previous_download=digest.hexdigest()==earlier)
        if len(checks)!=12:
            raise ValueError('Expected all 12 snapshot artifacts')
        module = 'marigold_depth_estimation.py'
        community = (prior/module).read_bytes()
        (stage/module).write_bytes(community)
        manifest = dict(source=archive.name, revision=root.name, files=checks,
                        community_pipeline_sha256=sha256(community).hexdigest())
        (stage/'verified_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
        stage.rename(output)
    return manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','prior','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive,args.prior,args.output),indent=2))
