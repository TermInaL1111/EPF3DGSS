"""Feed unmodified Replica JPEGs to IncEventGS's official README command. No metric implementation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,hashlib,subprocess,json,csv,statistics,math
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
UP=Path('/data/userwj/projects/epf-deps/IncEventGS')
INC=Path('/data/userwj/epf-runs/inceventgs/replica_official')
REV='28d070f5c5eff1c62869006741a1c794ef587c14'
NATIVE='--native' in sys.argv
SAVE=ROOT/'results'/('inc_native_1220' if NATIVE else 'inc_official_1220')
NOTE=ROOT/'md/nextplan/1220_temporal'
SCENES=['room0','room2','office0','office2','office3']
METHODS={'IncEventGS':None,'ordered':'temporal_1220','pooled':'temporal_1220','sharp':'transfer_real','graph_20k':'scene_1217'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def one(args):
    name,s=args
    target=SAVE/s/name
    folder=INC/s/'event_only/img_eval'
    with (NOTE.parent/'1215_indoor_protocol/replica_intervals.csv').open() as stream:
        manifest=[r for r in csv.DictReader(stream) if r['scene']==s]
    assert len(manifest)==49
    if name=='IncEventGS':data=read(INC/s/'scores.json')
    elif NATIVE:
        src=target
        data=read(src/'render.json')
        assert data['revision']==REV and data['program']==sha(ROOT/'scripts/inc_replica_render.py')
        assert data['head']==read(ROOT/'results'/METHODS[name]/s/name/'result.json')['audit']['head']
    else:
        src=ROOT/'results'/METHODS[name]/s/name
        data=read(src/'result.json')
    assert len(data['rows'])==49
    for kind in ['est','gt']:(target/kind).mkdir(parents=True,exist_ok=True)
    hashes={}
    for row,ref in zip(data['rows'],manifest,strict=True):
        i=int(ref['query_frame'])
        t=float(ref['query_t_s'])
        file=f'f{i}_{t:07.3f}s.jpg'
        gt=folder/'gt'/file
        assert sha(gt)==ref['gt_jpg_sha256'],gt
        if name=='IncEventGS':
            pred=folder/'est'/file
            assert sha(pred)==data['render_sha256'][str(i)]
        else:
            assert i==row['frame'] and abs(t-row['timestamp_s'])<1e-7
            pred=src/'est'/file if NATIVE else src/f'frame{i:06}.jpg'
            assert sha(pred)==row['jpeg_sha256']
        for label,f,mode in [('est',pred,'L'),('gt',gt,'RGB')]:
            with Image.open(f) as img:assert img.mode==mode and img.size==(768,480)
            dst=target/label/file
            if not dst.exists():dst.symlink_to(f)
            assert dst.resolve()==f.resolve()
        hashes[file]=[sha(pred),sha(gt)]
    for k in ['est','gt']:assert sorted(p.name for p in (target/k).glob('*'))==sorted(hashes)
    with (target/'official.log').open('w') as out:
        subprocess.run(['sh','auto_single.sh',str(target),'est','gt'],cwd=UP/'metrics/event_nerf',
                       stdout=out,stderr=subprocess.STDOUT,check=True)
    log=(target/'official.log').read_text()
    assert 'Traceback' not in log and 'Error processing' not in log, target
    for k in ['est_3ch','est_3ch_corr']:assert sorted(p.name for p in (target/k).glob('*'))==sorted(hashes)
    vals={k:(target/(k+'_est.txt')).read_text().strip().splitlines() for k in ('psnr','ssim','lpips')}
    metrics={k:float(v[-1]) for k,v in vals.items()}
    metrics['direct']=float(vals['psnr'][-3])
    assert all(map(math.isfinite,metrics.values()))
    print(s,name,metrics,flush=True)
    return dict(scene=s,method=name,metrics=metrics,output=vals,jpeg_pairs=hashes)

def main():
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=UP,text=True).strip()==REV
    paths=['main.py','README.md']+['metrics/event_nerf/'+f for f in ('auto_single.sh','comppsnr.py','compssim.py','complpips.py','grey2rgb.py')]
    for f in paths:assert (UP/f).read_bytes()==subprocess.check_output(['git','show',REV+':'+f],cwd=UP)
    with ThreadPoolExecutor(5) as pool:
        if NATIVE:
            rows=list(pool.map(one,[('IncEventGS',s) for s in SCENES]))
            for s in SCENES:
                import time
                for tick in range(1800):
                    if all((SAVE/s/m/'render.json').is_file() for m in METHODS if m!='IncEventGS'):break
                    time.sleep(2)
                else:raise TimeoutError(s)
                rows.extend(pool.map(one,[(m,s) for m in METHODS if m!='IncEventGS']))
        else:rows=list(pool.map(one,[(m,s) for m in METHODS for s in SCENES]))
    avg={m:{k:statistics.mean(r['metrics'][k] for r in rows if r['method']==m)
         for k in ['psnr','ssim','lpips','direct']} for m in METHODS}
    print(avg)
    (NOTE/('inc_native_replica.json' if NATIVE else 'inc_official_replica.json')).write_text(json.dumps(dict(upstream=REV,files={f:sha(UP/f) for f in paths},
        program=sha(Path(__file__)),mean=avg,rows=rows),indent=1)+'\n')
if __name__=='__main__':main()
