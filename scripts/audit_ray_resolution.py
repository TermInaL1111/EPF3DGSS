"""Pair each native 224 ray-head run with its identical-initialization 504 run."""
import json
from statistics import fmean
from pathlib import Path
import torch
from audit_nvs_504 import digest, read, index, scores, METRICS
from summarize_depth_gauge import frames
from audit_ray_heads import WORK

LOW = WORK.parent/'ray_heads_224_1209'
ARMS = ('control','plane','gray','supervised')

def audit():
    torch.set_num_threads(4)
    out = {}
    for arm in ARMS:
        lo,hi = [w/f'{arm}_train' for w in (LOW,WORK)]
        l,h = [read(p/'config.json') for p in (lo,hi)]
        assert {k for k in l.keys()|h.keys() if l.get(k)!=h.get(k)}=={'out','image_size'}
        assert l.get('image_size',224)==224 and h['image_size']==504
        assert read(lo/'initial_parameters.json')==read(hi/'initial_parameters.json')
        inputs = [(w/f'{arm}.inputs.sha256').read_text() for w in (LOW,WORK)]
        assert inputs[0]==inputs[1]
        for line in inputs[0].splitlines():
            sha,path=line.split(maxsplit=1)
            assert digest(Path(path))==sha
        def schedule(folder):
            return [(r['step'],r['sequence'],r['frame']) for r in map(json.loads,(folder/'train.jsonl').read_text().splitlines())]
        order=schedule(lo)
        assert order==schedule(hi) and [r[0] for r in order]==list(range(1,12001))
        ss = [read(p/'scale_initialization.json') for p in (lo,hi)]
        assert [[(r['sequence'],r['frame']) for r in v['training_frames']] for v in ss].count(
            [(r['sequence'],r['frame']) for r in ss[0]['training_frames']])==2
        geom=torch.load(l['geometry_checkpoint'],map_location='cpu',weights_only=True)['model']
        rows={}
        keys=None
        for width,p in ((224,lo),(504,hi)):
            wt=p/'step_012000.pt'
            ck=torch.load(wt,map_location='cpu',weights_only=True)
            assert ck['step']==12000 and ck['head']==l['head'] and ck.get('image_size',224)==width
            assert all(torch.equal(v,ck['model'][k]) for k,v in geom.items())
            short=index(read(p/'val_012000.json'),144)
            wide=read(p/'wide.json')
            assert wide['weights_sha256']==digest(wt)
            wide_rows={frames(r):r for r in wide['results']}
            ids=(short.keys(),wide_rows.keys(),wide['camera_manifest_sha256'])
            if keys is None:keys=ids
            else:assert keys==ids
            assert len(wide_rows)==len(wide['results'])==72
            res=dict(sha256=wide['weights_sha256'],scale=ss[int(width==504)]['scale'])
            for domain,n in [('dsec',27),('eventscape',117)]:
                sub={k:v for k,v in short.items() if k[0].startswith('Town')==(domain=='eventscape')}
                assert len(sub)==n
                res[domain]=scores(sub)
            for group,offset in [('wide',None),('60',60)]:
                sub=[r for k,r in wide_rows.items() if offset is None or k[-1]==offset]
                assert len(sub)==(72 if offset is None else 18)
                res[group]={m:{k:fmean(r['scores'][label][k] for r in sub) for k in METRICS}
                            for m,label in [('matched','epf_predicted'),('zero','epf_zero')]}
            rows[str(width)]=res
        out[arm]=rows
        ref='control' if arm=='plane' else 'plane' if arm!='control' else 'control'
        delta={k:rows['224'][k]['matched']['psnr']-out[ref]['224'][k]['matched']['psnr']
               for k in ('dsec','eventscape','wide','60')}
        rows.update(reference224=ref, gains224=delta, selected224=min(delta.values())>=-.02 and
                    max(delta[k] for k in ('dsec','eventscape','wide'))>=.05)
    return out

if __name__=='__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
