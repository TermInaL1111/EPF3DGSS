"""Recompute texture and LPIPS controls on frozen test rasters, never for selection."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import cv2
import numpy as np
import torch
from image_metrics import PerceptualMetrics
from audit_nvs_504 import read, digest
from audit_ray_heads import WORK


def texture(image):
    dx,dy = [cv2.Sobel(image,cv2.CV_32F,i,1-i,ksize=3) for i in (0,1)]
    return np.hypot(dx,dy).mean(), np.abs(image-cv2.GaussianBlur(image,(0,0),1.5)).mean()


@torch.inference_mode()
def audit(arm):
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    models = PerceptualMetrics('cpu')
    folder = WORK/f'{arm}_holdout'
    result = {}
    for domain,n in [('dsec',21),('eventscape',463)]:
        records = read(folder/f'val_test_{domain}.json')
        assert len(records)==n
        subset = set(np.linspace(0,n-1,7,dtype=int))
        rows = []
        for i,r in enumerate(records):
            path = folder/r['query_rasters']['file']
            assert digest(path)==r['query_rasters']['sha256']
            with np.load(path) as z:
                x,y = z['matched'],z['target']
            assert x.shape==y.shape==((480,640) if domain=='dsec' else (256,512)) and x.min()>=0 and x.max()<=1.0001
            gx,hx = texture(x)
            gy,hy = texture(y)
            values = dict(gradient_ratio=float(gx/gy), highpass_ratio=float(hx/hy),
                          vgg=r['matched_lpips_vgg'],alex=r['matched_lpips_alex'])
            if i in subset:
                def score(a,b):
                    ta,tb = [torch.from_numpy(im)[None] for im in (a,b)]
                    return float(models.vgg_loss(ta,tb))
                slope = ((x-x.mean())*(y-y.mean())).mean()/max(x.var(),1e-10)
                corrected = ((x-x.mean())*slope+y.mean()).clip(0,1)
                values.update(replay=score(x,y),self_test=score(y,y),affine_oracle=score(corrected,y),
                              gt_blur_sigma4=score(cv2.GaussianBlur(y,(0,0),4),y),
                              half=score(*(cv2.resize(im,(x.shape[1]//2,x.shape[0]//2),interpolation=cv2.INTER_AREA) for im in (x,y))))
                assert abs(values['replay']-values['vgg'])<.002 and abs(values['self_test'])<1e-6
            rows.append(dict(sequence=r['sequence'],frame=r['frame'],values=values))
        result[domain] = dict(windows=n,shape_hw=list(x.shape),diagnostic_subset=sorted(int(i) for i in subset),
                              means={k:fmean(r['values'][k] for r in rows if k in r['values'])
                                     for k in rows[0]['values']},rows=rows)
        print(domain,result[domain]['means'],flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=('plane','surface','control'))
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.arm),indent=2,allow_nan=False)+'\n')
