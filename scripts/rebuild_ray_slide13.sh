#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export PYTHONPATH=/home/userwj/.cache/uv/archive-v0/HxmqQhLLAl16O11O:"$PYTHONPATH"
deck=md/nextplan/1203_EPF3DGSS_academic.pptx
pixel=results/nvs_pixel_attributes_1207
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
python - "$tmp" <<'PYMERGE'
import sys,json
from hashlib import sha256
from pathlib import Path
r=Path('results/ray_heads_1208')
d=json.loads((r/'holdout/scores.json').read_text())
for arm in ('gray','supervised'):
    assert arm in json.loads((r/'refine/refine_selection.json').read_text())['ordered']
    d['arms'][arm]=json.loads((r/f'refine/{arm}.holdout.json').read_text())['arms'][arm]
for arm, dirname in (('single_budget', 'equal_budget'), ('detail', 'detail')):
    archive = r / dirname
    holdout = archive / 'holdout.json'
    if not holdout.is_file():
        continue
    checksums = {str(Path(name)): hash_ for hash_, name in
                 (line.split(maxsplit=1) for line in (archive / 'archive.sha256').read_text().splitlines())}
    for file in ('validation.json', 'holdout.json'):
        assert sha256((archive / file).read_bytes()).hexdigest() == checksums[file]
    validation = json.loads((archive / 'validation.json').read_text())
    selected = validation[arm]['selected'] if arm == 'single_budget' else validation['selected']
    weight = (validation[arm] if arm == 'single_budget' else validation['arms'][arm])['sha256']
    scores = json.loads(holdout.read_text())['arms'][arm]
    assert selected and scores['weight_sha256'] == weight
    d['arms'][arm] = scores
for study in ('queries', 'feedback', 'spatial_control', 'contrast'):
    archive = Path('results/ray_research_504_1209') / study
    checksum_path = archive / 'archive.sha256'
    if not checksum_path.is_file():
        continue
    checksums = {str(Path(name)): hash_ for hash_, name in
                 (line.split(maxsplit=1) for line in checksum_path.read_text().splitlines())}
    files = {name: (archive / name).read_bytes() for name in ('validation.json', 'holdout.json') if name in checksums}
    assert all(sha256(content).hexdigest() == checksums[name] for name, content in files.items())
    validation = json.loads(files['validation.json'])
    arm = validation['selected']
    if arm is None:
        assert 'holdout.json' not in files
        continue
    holdout = json.loads(files['holdout.json'])
    scores = holdout['arms'][arm]
    assert scores['weight_sha256'] == validation['arms'][arm]['weight_sha256']
    assert holdout['camera_manifest_sha256'] == validation['camera_manifest_sha256']
    assert holdout['arms']['supervised']['weight_sha256'] == d['arms']['supervised']['weight_sha256']
    d.setdefault('validated_continuations', {})[arm] = scores
Path(sys.argv[1]).write_text(json.dumps(d))
PYMERGE
new_rows=()
native=results/ray_heads_224_1209/holdout.json
common=results/ray_heads_1208/inceventgs/holdout.json
if [[ -s "$native" ]]; then new_rows+=(--native-ray-holdout "$native"); fi
if [[ -s "$common" ]]; then new_rows+=(--ray-common-holdout "$common"); fi
python scripts/update_nvs_slide13.py "$deck" results/nvs_resolution_1207/final/page13.json "${1:?output pptx}" \
    --rgb-audit results/nvs_resolution_1207/rgb_objective/holdout_audit.json \
    --head-holdout-audit "$pixel/final/holdout.json" \
    --head224-holdout-audit "$pixel/native224/holdout_audit.json" \
    --strict-pixel-audit "$pixel/inceventgs_orientation_gauge/holdout.json" \
    --layers-holdout "$tmp" "${new_rows[@]}"
