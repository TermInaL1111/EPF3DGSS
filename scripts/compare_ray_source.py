"""Compare source gray reconstruction and target metrics on identical validation windows."""
import json
import math
from pathlib import Path
from statistics import fmean

root = Path('results/ray_heads_1208/refine')
report = {}
reference = {}
for arm in ('gray','joint','supervised'):
    rows = json.loads((root/f'{arm}_train/val_012000.json').read_text())
    assert len(rows)==144
    report[arm] = {}
    for domain,n in [('DSEC',27),('EventScape',117)]:
        group = [r for r in rows if r['sequence'].startswith('Town')==(domain=='EventScape')]
        assert len(group)==n
        out = report[arm][domain] = {}
        for m in ('matched','zero'):
            obs = [r[f'{m}_source_raster'] for r in group]
            ids = [(r['sequence'],r['sources'],r['target'],v['pixels'],v['horizontal_pairs'],v['vertical_pairs'])
                   for r,v in zip(group,obs)]
            assert reference.setdefault((domain,m),ids)==ids
            def total(key):
                return sum(sum(v[key]) for v in obs)
            out[m] = dict(source_psnr_pooled=-10*math.log10(total('squared_error')/total('pixels')),
                          source_gradient_mae=(total('horizontal_absolute_error')+total('vertical_absolute_error'))/
                                              (total('horizontal_pairs')+total('vertical_pairs')),
                          target_psnr=fmean(r[m+'_psnr'] for r in group),
                          target_lpips=fmean(r[m+'_lpips_vgg'] for r in group))
print(json.dumps(report,indent=2))
