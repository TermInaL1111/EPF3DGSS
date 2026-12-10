"""Attribute the frozen rendering difference to Gaussian properties on fixed pixels."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw

from audit_spatial_query_coverage import query_key, read, verified_image


def shapley(values):
    return [sum((values[s | bit] - values[s]) / (4 * comb(3,s.bit_count()))
                for s in range(16) if not s & bit) for bit in (1,2,4,8)]


def preview(mix, path, key):
    panes = [('target','Target'),('epf_predicted','Parent'),('attr_15','Far-trained'),
             ('attr_01','Swap centers'),('attr_02','Swap shape'),('attr_04','Swap opacity'),
             ('attr_08','Swap gray')]
    canvas = Image.new('L',(4*320,2*264),255)
    pen = ImageDraw.Draw(canvas)
    for i,(label,caption) in enumerate(panes):
        x,y = i%4*320,i//4*264
        pixels = np.rint(mix[label].clip(0,1)*255).astype(np.uint8)
        canvas.paste(Image.fromarray(pixels).resize((320,240),Image.Resampling.BOX),(x,y))
        pen.text((x+6,y+244),caption,fill=0)
    pen.text((966,276),f'{key[0]} / target {key[2]}',fill=0)
    canvas.save(path)


def audit(work, preview_path=None):
    folder = work/'attribute_factorial'
    report = read(folder/'wide.json')
    groups = ['centers','shape','opacity','gray']
    assert report['attribute_groups'] == [['centers'],['scales','quats'],['opacity'],['gray']]
    refs = []
    for arm, key in [('parent','weights_sha256'),('far','ray_attribute_donor_sha256')]:
        reference = read(work/'coverage'/arm/'wide.json')
        assert reference['weights_sha256'] == report[key]
        assert reference['camera_manifest_sha256'] == report['camera_manifest_sha256']
        refs.append({query_key(r):r for r in reference['results']})
    cohort = [query_key(r) for r in report['results']]
    assert len(cohort) == 72 and set(cohort) == refs[0].keys() == refs[1].keys()
    results = []
    for row in report['results']:
        key = query_key(row)
        with (verified_image(folder,row['query_rasters']) as mix,
              verified_image(work/'coverage/parent',refs[0][key]['query_rasters']) as a,
              verified_image(work/'coverage/far',refs[1][key]['query_rasters']) as b):
            target = mix['target']
            assert np.array_equal(target,a['target']) and np.array_equal(target,b['target'])
            for label, endpoint in [('epf_predicted',a),('attr_15',b)]:
                assert np.max(np.abs(mix[label]-endpoint['epf_predicted'])) < 1e-5
            if preview_path and key == min(k for k in cohort if k[2]>max(k[1])):
                preview(mix,preview_path,key)
            common = (a['epf_predicted_alpha'] >= .5) & (b['epf_predicted_alpha'] >= .5)
            values = {'full':[], 'common':[]}
            for i in range(16):
                label = f'attr_{i:02d}' if i else 'epf_predicted'
                error = np.square(mix[label].astype(np.float64)-target)
                values['full'].append(float(error.mean()))
                values['common'].append(float(error[common].sum()/error.size))
                score = row['scores'][label]
                assert abs(-10*np.log10(values['full'][-1])-score['psnr']) < .002
                assert abs(values['common'][-1]-score['common_mse_contribution']) < 1e-6
        effects = {}
        for scope, vals in values.items():
            phi = shapley(vals)
            assert abs(sum(phi)-(vals[-1]-vals[0])) < 1e-10
            effects[scope] = dict(zip(groups,phi,strict=True))
        results.append(dict(sequence=key[0], sources=key[1], target=key[2], extrapolation=key[2]>max(key[1]),
                            raster_sha256=row['query_rasters']['sha256'], mse=values, effects=effects))
    summary = {}
    for split, rows in [('wide',results),('extrapolation',[r for r in results if r['extrapolation']])]:
        assert len(rows) == (18 if split == 'extrapolation' else 72)
        summary[split] = {scope:{g:fmean(r['effects'][scope][g] for r in rows) for g in groups}
                          for scope in ('full','common')}
    return dict(summary=summary,rows=results,definition='Shapley differences of full-image-normalized MSE, far minus parent',
                source=report['weights_sha256'],donor=report['ray_attribute_donor_sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--preview',type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.work,args.preview),indent=2,allow_nan=False)+'\n')
