"""Archive official IncEventGS Replica reruns with their paired EPF reference."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from shutil import copy2, copytree
from statistics import fmean, median
from tempfile import TemporaryDirectory

SCENES = ('office2', 'office3', 'room0')
ALL_SCENES = ('office0', 'office2', 'office3', 'room0', 'room2')


def read(path):
    return json.loads(path.read_text())


def hash_content(path):
    return sha256(path.read_bytes()).hexdigest()


def image_hashes(folder):
    hashes = {}
    for picture in folder.glob('*.jpg'):
        match = re.fullmatch(r'f(\d+)_([\d.]+)s\.jpg', picture.name)
        if match is None:
            raise ValueError(f'Invalid image filename: {picture}')
        frame = str(int(match[1]))
        if frame in hashes:
            raise ValueError(f'Duplicate frame in {folder}: {frame}')
        hashes[frame] = hash_content(picture)
    return hashes


def validate_files(folder, score):
    for role, digest in score['trajectory']['sha256'].items():
        file = folder / 'global_BA' / score['trajectory']['files'][role]
        if hash_content(file) != digest:
            raise ValueError(f'Different {role} trajectory in {folder}')
    for role, digest_key in (('est','render_sha256'), ('gt','target_sha256')):
        if image_hashes(folder / 'img_eval' / role) != score[digest_key]:
            raise ValueError(f'{role} images differ from scored artifacts in {folder}')


def archive_scene(workspace, destination, epf):
    cohort = read(workspace / 'cohort.json')
    score = read(workspace / 'scores.json')
    epf_scores = read(epf)
    frames = cohort['query_frames']
    if (score['cohort_sha256'] != hash_content(workspace / 'cohort.json')
            or cohort['resolved_config_sha256'] != hash_content(workspace / 'config.yaml')
            or cohort['epf_evaluation_sha256'] != hash_content(epf)
            or [row['frame'] for row in score['rows']] != frames
            or [row['target_frame'] for row in epf_scores['rows']] != frames):
        raise ValueError(f'{workspace.name}: scored query frames differ from the preregistered cohort')
    for mode in ('direct', 'log_affine'):
        for metric, value in score['scores'][mode].items():
            if metric != 'psnr_pooled' and fmean(row[mode][metric] for row in score['rows']) != value:
                raise ValueError(f'{workspace.name}: {mode} {metric} fails replay')
    trajectory = score['trajectory']
    if (set(trajectory['sha256']) != {'est','gt'} or len(trajectory['errors_m']) != trajectory['frames']
            or trajectory['frames'] != len(cohort['train_frames']) - 1
            or not isclose(trajectory['ate_m'], fmean(v**2 for v in trajectory['errors_m'])**.5)):
        raise ValueError(f'{workspace.name}: ATE fails replay')

    destination.mkdir(parents=True, exist_ok=True)
    for name in ('cohort.json', 'config.yaml'):
        live, archived = workspace / name, destination / name
        if archived.exists() and hash_content(archived) != hash_content(live):
            raise ValueError(f'{workspace.name}: {name} differs from the archive')
        if not archived.exists():
            copy2(live, archived)
    artifacts = destination / 'reproduction'
    if artifacts.exists():
        if read(artifacts/'scores.json') != score:
            raise ValueError(f'Saved score differs from {workspace.name}')
        validate_files(artifacts / 'event_only', score)
    else:
        with TemporaryDirectory(dir=destination) as scratch:
            stage = Path(scratch) / 'reproduction'
            stage.mkdir()
            raw = workspace / 'event_only'
            validate_files(raw, score)
            for name in ('scores.json', 'runtime.log'):
                copy2(workspace / name, stage / name)
            dest = stage / 'event_only/global_BA'
            dest.mkdir(parents=True)
            for role in trajectory['sha256']:
                file = raw / 'global_BA' / trajectory['files'][role]
                copy2(file, dest / file.name)
            copytree(raw / 'img_eval', stage / 'event_only/img_eval')
            for index in (0, len(frames)//2, len(frames)-1):
                name = f'inc_frame{frames[index]:06}.png'
                copy2(workspace / name, stage / name)
            validate_files(stage / 'event_only', score)
            stage.rename(artifacts)

    return dict(
        queries=len(frames), source_events_loaded=cohort['source_events_loaded'],
        source_events_span_seconds=cohort['source_events_span_seconds'],
        inceventgs=dict(scores=score['scores'], ate_m=trajectory['ate_m'], runtime=score['timing'],
                        query_camera=score['camera']),
        epf=dict(scores=epf_scores['scores'], ate_m=epf_scores['trajectory']['ate_m'],
                 forward_render_median_seconds=median(row['forward_render_seconds'] for row in epf_scores['rows']),
                 query_camera=epf_scores['target_camera']),
    )


def write_comparison(live, archive, epf, scenes=SCENES, name='comparison.json'):
    summary = {scene: archive_scene(live / scene, archive / scene, epf / scene / 'results.json')
               for scene in scenes}
    output = archive / name
    payload = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    if output.exists():
        if output.read_text() != payload:
            raise ValueError('Existing Replica comparison differs from the replay')
    else:
        with output.open('x') as stream:
            stream.write(payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('live', 'archive', 'epf'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--five', action='store_true', help='Archive the full five-scene local comparison')
    args = parser.parse_args()
    if args.five:
        write_comparison(args.live, args.archive, args.epf, ALL_SCENES, 'five_scene_comparison.json')
    else:
        write_comparison(args.live, args.archive, args.epf)
