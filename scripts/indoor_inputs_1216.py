"""Deterministic 8-source training schedule and lossless local event cache."""
from pathlib import Path
import os, json, random, hashlib, itertools, collections
import numpy as np
import cv2,lz4.frame
from tartanair_data import TartanAirSequence
from event_dvlt import voxelize
ROOT=Path(__file__).resolve().parents[1]
PRO=ROOT/'md/nextplan/1215_indoor_protocol'
MAN=json.loads((PRO/'tartanair_manifest.json').read_bytes())
SPLIT=json.loads((PRO/'review/split_45.json').read_bytes())
OUT=ROOT/'md/nextplan/1216_heads'
CACHE=Path.home()/'.cache/epf_h0_1216'
def plan():
    rng=random.Random(11)
    groups=collections.defaultdict(list)
    val=collections.defaultdict(list)
    for subset in ('train','val'):
        assert SPLIT[subset]==MAN['split'][subset]
        for seq in SPLIT[subset]:
            env=seq.split('/')[0]
            a=MAN['sequences'][seq]
            bad=set(a['packet_counts']['frames_below_min_events_list'])
            rows=[(seq,i) for i in range(1,a['frames']-14) if bad.isdisjoint(range(i,i+15,2))]
            assert rows
            if subset=='train':groups[env].extend(rows)
            else:
                take=[]
                for row in rows:
                    if not take or row[1]>=take[-1][1]+15: take.append(row)
                val[env].append(take)
    assert len(groups)==12 and len(val)==3 and not groups.keys()&val.keys()
    def draw(v):
        while True:
            rng.shuffle(v)
            yield from v
    pools={e:draw(v) for e,v in groups.items()}
    train=[next(pools[e]) for _ in range(1000) for e in rng.sample(list(groups),12)]
    dev=[]
    for v in val.values():
        dev.extend([x for t in itertools.zip_longest(*v) for x in t if x][:16])
    return dict(train=train,val=dev)
def source(seq): return TartanAirSequence('/data/userwj/datasets/TartanAirV2',seq,image_size=(480,640))
def store(path,arr):
    tmp=path.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_bytes(lz4.frame.compress(arr.tobytes(),content_checksum=True))
    tmp.replace(path)
def build(seq):
    cv2.setNumThreads(1)
    folder=CACHE/seq
    folder.mkdir(exist_ok=True,parents=True)
    s=source(seq)
    try:
        count={}
        for i in range(1,MAN['sequences'][seq]['frames']):
            path=folder/f'g{i}'
            if not path.exists():store(path,cv2.cvtColor(s.rgb(i),cv2.COLOR_RGB2GRAY))
            if i not in s.ends:continue
            path=folder/f'v{i}'
            if not path.exists():store(path,voxelize(s.packet(i)).numpy())
            count[i]=s.ends[i][1]-s.ends[i][0]
        (folder/'counts.json').write_text(json.dumps(count))
        print(seq,len(count),flush=True)
    finally:s.close()
if __name__=='__main__':
    from multiprocessing import Pool
    p=plan()
    print(len(p['train']),len(p['val']),flush=True)
    path=OUT/'schedule.json'
    raw=json.dumps(p).encode()
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
    with Pool(6) as pool:pool.map(build,SPLIT['val']+SPLIT['train'],chunksize=1)
