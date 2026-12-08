"""Compare mean per-image MSE contributions on the original Zurich validation queries."""
import json
from pathlib import Path
from statistics import fmean

from summarize_depth_gauge import frames
from audit_nvs_504 import read

root = Path('results/ray_heads_1208')
report = {}
for arm in ('control','heatmap','frequency'):
    original = read(root/f'final/{arm}_train/wide.json')
    replay = read(root/f'coverage/{arm}.coverage.json')
    for name in ('weights_sha256','camera_manifest_sha256'):
        assert original[name]==replay[name]
    baseline = {frames(r):r for r in original['results']}
    paired = {frames(r):r for r in replay['results']}
    assert baseline.keys()==paired.keys() and len(paired)==len(replay['results'])==72
    report[arm] = {}
    for mode in ('epf_predicted','epf_zero'):
        error = max(abs(r['scores'][mode]['psnr']-baseline[k]['scores'][mode]['psnr']) for k,r in paired.items())
        assert error < .002
        report[arm][mode] = dict(max_replay_error_db=error)
        for offset in (10,25,40,60):
            rows = [r['scores'][mode] for k,r in paired.items() if k[-1]==offset]
            assert len(rows)==18
            assert all(abs(r['low_mse']+r['covered_mse']-10**(-r['psnr']/10))<1e-6 for r in rows)
            report[arm][mode][offset] = {m:fmean(r[m] for r in rows) for m in
                                        ('psnr','low_fraction','mean_alpha','low_mse','covered_mse')}
print(json.dumps(report,indent=2,allow_nan=False))
