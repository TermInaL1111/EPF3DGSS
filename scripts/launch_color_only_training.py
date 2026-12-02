"""Run the equal-budget color-head experiment on GPU 1, then gate held-out scoring."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys

from verify_color_only_training import ARMS, digest

repo = Path(__file__).resolve().parents[1]
runs = Path('/data/userwj/epf-runs')
root = runs/'color_only_training'
backups = runs/'weight_backups/2026-12-02_color_only_training'


def run(arm, phase):
    with (root/f'{phase}_{arm}.log').open('x') as stream:
        subprocess.run(['bash','scripts/run_color_only_training.sh',arm,phase],cwd=repo,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def main():
    subprocess.run(['sha256sum','-c',str(runs/'weight_backups/2026-12-02_photometric_sweep/input_sha256.txt')],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda arm: run(arm,'train'),ARMS))
    choice = root/'selection.json'
    subprocess.run([sys.executable,'scripts/verify_color_only_training.py',str(root),str(choice)],
                   cwd=repo,check=True)
    selected = json.loads(choice.read_text())
    for arm, checkpoints in selected['checkpoints'].items():
        (backups/arm).mkdir(parents=True,exist_ok=True)
        for step, entry in checkpoints.items():
            name = f'step_{int(step):06}.pt'
            copy2(root/arm/name,backups/arm/name)
            if digest(backups/arm/name) != entry['sha256']:
                raise ValueError(f'Backup disagrees with {arm} checkpoint {name}')
    copy2(choice,backups/choice.name)
    if selected['selected'] == 'source':
        for arm in ARMS:
            run(arm,'test')


if __name__ == '__main__':
    main()
