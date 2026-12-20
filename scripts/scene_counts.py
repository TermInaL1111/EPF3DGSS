"""Cache only signed and unsigned event counts. No image reads, pose input or RGB shortcuts."""
from pathlib import Path
import hashlib,json,os,time
from multiprocessing import Pool
import numpy as np
import lz4.frame
from indoor_inputs_1216 import CACHE,source,SPLIT,MAN
ROOT=Path(__file__).resolve().parents[1]
NOTES=ROOT/'md/nextplan/1217_scene'
COUNTS=CACHE.parent/'epf_interval_1217'
def needed():
    schedule=json.loads((ROOT/'md/nextplan/1216_heads/schedule.json').read_bytes())
    tasks={}
    for s,i in schedule['val']+schedule['train']:
        tasks.setdefault(s,set()).update(range(i+1,i+15))
    assert set(tasks)==set(SPLIT['train']+SPLIT['val'])
    return [(s,sorted(v)) for s,v in tasks.items()]
def loadcount(path):
    b=lz4.frame.decompress(path.read_bytes())
    return np.frombuffer(b,np.int16).reshape(2,640,640)
def build(task):
    import cv2
    cv2.setNumThreads(1)
    s,frames=task
    folder=COUNTS/s
    folder.mkdir(exist_ok=True,parents=True)
    src=source(s)
    start=time.time()
    try:
        audit={}
        for i in frames:
            dest=folder/str(i)
            lo=src._lower_bound((i-1)*100000000)
            hi=src._lower_bound(i*100000000)
            if dest.exists():a=loadcount(dest)
            else:
                def read(k):return src._events[k][lo:hi].astype(np.int32)
                pos=read('x')+640*read('y')+409600*read('p')
                cnt=np.bincount(pos,minlength=819200).reshape(2,640,640)
                assert cnt.max()<16000
                a=cnt.astype(np.int16)
                tmp=dest.with_suffix('.tmp'+str(os.getpid()))
                tmp.write_bytes(lz4.frame.compress(a.tobytes(),content_checksum=True))
                tmp.replace(dest)
            assert a.sum()==hi-lo
            audit[i]=[lo,hi,hashlib.sha256(a).hexdigest()]
        (folder/'audit.json').write_text(json.dumps(audit))
        print(s,len(frames),round(time.time()-start,1),flush=True)
    finally:src.close()
if __name__=='__main__':
    jobs=needed()
    print(len(jobs),sum(map(lambda x:len(x[1]),jobs)))
    with Pool(6) as pool:pool.map(build,jobs,chunksize=1)
    print('complete')
