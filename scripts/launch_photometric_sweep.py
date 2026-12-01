import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

repo = Path(__file__).resolve().parents[1]
runs = Path('/data/userwj/epf-runs')
out = runs / 'photometric_sweep'
backups = runs / 'weight_backups/2026-12-02_photometric_sweep'
watches = (
    'epf-boundary-weak-recovery', 'epf-boundary-tiled-recovery',
    'epf-boundary-recovery-auto-archive',
)
arms = ('control', 'mse', 'mse_gradient')
out.mkdir(exist_ok=True)


def wait_for_unit(name):
    pid = int(subprocess.check_output(['systemctl', '--user', 'show', name, '-p', 'MainPID', '--value']))
    if not pid:
        return
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        select.select([fd], [], [])
    finally:
        os.close(fd)


def run_arm(arm, mode):
    with (out / f'{mode}_{arm}.log').open('x') as log:
        subprocess.run(['bash', 'scripts/run_photometric_sweep.sh', arm, '1', mode],
                       cwd=repo, check=True, stdout=log, stderr=subprocess.STDOUT)


def summarize(name, *extra):
    subprocess.run([sys.executable, 'scripts/summarize_photometric_sweep.py', str(out),
                    str(out / name), *extra], cwd=repo, check=True)


for unit in watches:
    wait_for_unit(unit)
run_arm('mse_gradient', 'smoke')
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(partial(run_arm, mode='train'), arms))
summarize('selection.json')
selection = json.loads((out / 'selection.json').read_text())
with (backups / 'trained_sha256.txt').open('x') as manifest:
    for arm in arms:
        (backups / arm).mkdir()
        for step in (1000, 2000):
            relative = Path(arm) / f'step_{step:06}.pt'
            saved = backups / relative
            shutil.copy2(out / relative, saved)
            subprocess.run(['sha256sum', str(saved)], stdout=manifest, check=True)
subprocess.run(['sha256sum', '-c', str(backups / 'trained_sha256.txt')], check=True)
winner = selection['selected']
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(partial(run_arm, mode='test'), dict.fromkeys(('control', winner))))
summarize('comparison.json', '--selection', str(out / 'selection.json'))
