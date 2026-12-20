"""Read-only pose diagnosis AFTER official render. No target used to fit Sim(3)."""
from inc_official_replay import SCENES,ROOT,read,sha,INC
import numpy as np
import yaml,json
from scipy.spatial.transform import Rotation

def measure(record,ref,queries):
    src=np.asarray(record['source'])
    q=np.array([r['query_c2w'] for r in record['rows']])
    assert src.shape==(50,4,4) and q.shape==(49,4,4)
    x,y=src[1:,:3,3],ref[1:,:3,3]
    a,b=x-x.mean(0),y-y.mean(0)
    u,d,v=np.linalg.svd(b.T@a)
    signs=np.array([1.,1.,np.sign(np.linalg.det(u@v))])
    rot=(u*signs)@v
    scale=(d@signs)/(a*a).sum()
    assert scale>0
    def ate(pts,gt):
        err=scale*(pts-x.mean(0))@rot.T+y.mean(0)-gt
        return float(100*np.sqrt((err**2).sum(-1).mean()))
    # Relative motion from preceding source, removing any global rotation and translation.
    de=np.linalg.solve(src[:-1],q)
    dr=np.linalg.solve(ref[:-1],queries)
    r=Rotation.from_matrix(dr[:,:3,:3]).inv()*Rotation.from_matrix(de[:,:3,:3])
    tr=scale*de[:,:3,3]-dr[:,:3,3]
    return dict(source_ate_cm=ate(x,y),query_rmse_cm=ate(q[:,:3,3],queries[:,:3,3]),
                rel_t_cm=float(100*np.sqrt(np.mean((tr**2).sum(-1)))),
                rel_r_deg=float(np.degrees(np.sqrt(np.mean(r.magnitude()**2)))))

def main(balanced=False):
    out={}
    for s in SCENES:
        base=ROOT/'results'
        folder=base/('balanced_replica_1220' if balanced else 'dense_replica_1220')/s
        refdir=yaml.safe_load((INC/s/'config.yaml').read_bytes())['data']['datadir']
        from pathlib import Path
        traj=Path(refdir)/'traj.txt'
        ref=np.loadtxt(traj).reshape(-1,4,4)
        cohort=read(INC/s/'cohort.json')
        gt,query=ref[cohort['train_frames']],ref[cohort['query_frames']]
        res={}
        for m,dest in [('sparse',base/'inc_native_1220'/s/'sharp'),('linear',folder/'sharp_linear'),('direct',folder/'sharp_direct')]:
            rec=read(dest/'render.json')
            assert [r['frame'] for r in rec['rows']]==cohort['query_frames']
            assert rec['source']==read(dest.with_name(dest.name.replace('sharp','graph_20k'))/'render.json')['source']
            res[m]=measure(rec,gt,query)
        out[s]=dict(traj=sha(traj),metrics=res)
    avg={m:{k:np.mean([out[s]['metrics'][m][k] for s in SCENES]) for k in res[m]} for m in res}
    print(avg)
    (ROOT/'md/nextplan/1220_dense'/('balanced_poses.json' if balanced else 'poses.json')).write_text(json.dumps(dict(code=sha(Path(__file__)),mean=avg,rows=out),indent=1)+'\n')
if __name__=='__main__':
    main()
    main(True)
