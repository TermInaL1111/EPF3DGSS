"""Independent schedule, terminal selection and checkpoint audit. Never reads external scores."""
import hashlib,json,math,sys
import statistics as stats
from pathlib import Path
import datetime as dt
import torch
ROOT=Path(__file__).resolve().parents[1]
NOTE=ROOT/'md/nextplan/1220_temporal'
DOC=NOTE.parent/'1217_transfer'
RUN=Path('/data/userwj/epf-runs/tartanair_1215')
BASE=RUN/'temporal_1220/formal'
ARMS=['pooled','ordered']
NODES=range(0,20001,4000)
def read(path):return json.loads(path.read_bytes())
def h(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,x):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    tmp.replace(path)
def records(d):
    rows=[]
    for f in sorted(d.glob('train_*.jsonl')):
        start=int(f.name.split('_')[1])
        assert len(rows)>=start
        rows=rows[:start]
        with f.open() as stream:
            for j,line in enumerate(stream,start+1):
                if not line.endswith('\n'):break
                r=json.loads(line)
                assert r['step']==j
                rows.append(r)
    return rows
def audit(partial):
    torch.set_num_threads(2)
    assert h(NOTE/'protocol.md')=='0df5efb3b48e3d35444ee91582e4c47354d0af955c54d12d32cd74b32c5243d7'
    assert h(DOC/'plan.json')=='b14f15a655fc2c7f44c12bf4acdf85ac89573083fe801a455bfa1be0645165a5'
    plan=read(DOC/'plan.json')
    pkt,ct={},{}
    for s,meta in plan['files'].items():
        a=Path.home()/'.cache/epf_h0_1216'/s/'counts.json'
        b=Path.home()/'.cache/epf_interval_1217'/s/'audit.json'
        assert h(a)==meta['packets'] and h(b)==meta['counts'] and h(DOC/'poses'/(s+'.npy'))==meta['poses']
        pkt[s],ct[s]=read(a),read(b)
    summaries,train,configs={},{},{}
    for arm in ARMS:
        d=BASE/arm
        cfg=read(d/'config.json')
        configs[arm]=cfg
        assert cfg['arm']==arm and cfg['plan']==h(DOC/'plan.json')
        assert cfg['geometry']==h(RUN/'geometry_B_504_base_saag_realm_20k/step_012000.pt')
        assert cfg['sharp']==h(RUN/'transfer_real/formal/sharp/step_020000.pt')
        assert cfg['teacher']==h(Path('/data/userwj/checkpoints/epf/dvlt.safetensors'))
        for f,sha in cfg['code'].items():assert h(ROOT/f)==sha,f
        rows=records(d)
        train[arm]=rows
        assert partial or len(rows)==20000
        for j,r in enumerate(rows):
            s,i,_,_,seed=plan['train'][j]
            assert (r['seq'],r['frame'],r['seed'])==(s,i,seed)
            assert [pkt[s][str(t)] for t in range(i,i+15,2)]==r['counts']
            edges=[ct[s][str(t)][:2] for t in range(i+1,i+15)]
            assert all(a[1]==b[0] for a,b in zip(edges,edges[1:]))
            assert abs(edges[-1][1]-edges[0][0]-r['events'])<=1
            assert (r['total']-6144)%6==0 and 6144<r['total']<=6*98304+6144
            assert all(math.isfinite(x) for x in r.values() if isinstance(x,float))
        snaps={}
        for step in range(1000,20001,1000):
            file=d/f'step_{step:06}.pt'
            if partial and not file.exists():break
            st=torch.load(file,weights_only=True,map_location='cpu')
            assert st['config']==cfg and st['step']==step
            assert all(t.isfinite().all() for t in st['decoder'].values())
            assert all(int(t['step'])==step and torch.isfinite(t['exp_avg']).all() for t in st['optimizer']['state'].values())
            snaps[step]=h(file)
        nodes={}
        for j in NODES:
            fs=[d/f'{mode}_{j:06}.json' for mode in ('native','future')]
            if partial and not all(p.exists() for p in fs):break
            res={}
            for f,mode in zip(fs,['native','future']):
                rec=read(f)
                assert rec['step']==j and len(rec['rows'])==48
                assert [(r['seq'],r['frame']) for r in rec['rows']]==[(r[0],r[1]) for r in plan[mode]]
                for key,val in rec['avg'].items():
                    assert math.isclose(val,stats.mean(r[key] for r in rec['rows']),abs_tol=1.e-7)
                res[mode]=rec['avg']
            nodes[j]=dict(**res,score=.35*res['native']['cal']+.65*res['future']['cal'])
        recent=stats.mean(r['seconds'] for r in rows[-500:]) if rows else 0.
        summary=dict(steps=len(rows),nodes=nodes,snapshots=snaps,head=snaps.get(20000),
                     log_hashes={f.name:h(f) for f in sorted(d.glob('train_*.jsonl'))},config=cfg)
        if not partial:summary['score']=nodes[20000]['score']
        summaries[arm]=summary
        now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
        eta=now+dt.timedelta(seconds=recent*(20000-len(rows))+60*(6-len(nodes)))
        print(arm,len(rows),'mean sec',round(recent,3),'BJ ETA',eta.isoformat(timespec='minutes'),
              'snap',max(snaps,default=0),'dev',[(i,round(x['native']['cal'],4),round(x['future']['cal'],4)) for i,x in nodes.items()])
    assert {**configs['pooled'],'arm':'ordered'}==configs['ordered']
    for a,b in zip(*train.values()):
        for key in ['seq','frame','seed','lr','events','counts']:assert a[key]==b[key]
    print('verified paired steps',min(map(len,train.values())))
    if partial:return
    assert summaries['pooled']['head']!=summaries['ordered']['head']
    rank=sorted(ARMS,key=lambda a:-summaries[a]['score'])
    choice=dict(results=summaries,rank=rank,protocol=h(NOTE/'protocol.md'),audit=h(Path(__file__)))
    write(NOTE/'selection.json',choice)
if __name__=='__main__':audit('--partial' in sys.argv)
