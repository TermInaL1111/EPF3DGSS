"""Use the IncEventGS dataset, interpolation, renderer and JPEG writer on exported EPF maps."""
from pathlib import Path
import sys,os,json,yaml,subprocess
from inc_official_replay import ROOT,UP,INC,REV,SCENES,read,sha
import numpy as np
import torch
sys.path.insert(0,str(UP))
import main as inc
import gsplat
from inc_replica_streamed import bounded

BASE=Path('/data/userwj/epf-runs/tartanair_1215/temporal_1220/dense_maps')
OUT=ROOT/'results/dense_replica_1220'

@torch.no_grad()
def run(gpu):
    assert inc.__file__==str(UP/'main.py') and Path(gsplat.__file__).parent==UP/'gsplat'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=UP,text=True).strip()==REV
    for f in ['main.py','utils.py','datasets/dataset.py','gsplat/rendering.py']:
        assert (UP/f).read_bytes()==subprocess.check_output(['git','show',REV+':'+f],cwd=UP)
    for s in SCENES[gpu::2]:
        folder=OUT/s
        cohort=read(INC/s/'cohort.json')
        assert sha(INC/s/'config.yaml')==cohort['resolved_config_sha256'] and cohort['upstream_commit']==REV
        cfg=yaml.safe_load((INC/s/'config.yaml').read_bytes())
        assert not cfg['use_gt_pose_to_opt'] and cfg['evaluate_img'] and cfg['ctrl_knot_step']==1
        cfg['data'].update(output=str(folder),exp_name=f'loader{gpu}')
        (folder/f'loader{gpu}/img_eval/gt').mkdir(parents=True,exist_ok=True)
        runner=inc.SLAM.__new__(inc.SLAM)
        runner.config=cfg
        runner.dataset=bounded(cfg)
        runner.gs_cfg=inc.Config()
        runner.device=torch.device('cuda')
        ds=runner.dataset
        assert tuple(ds.val_img_idx)==tuple(cohort['query_frames'])
        assert len(ds.poses_ts)==50 and len(ds.val_img_ts)==49
        assert np.array_equal(ds.original_gt_poses_ts[cohort['train_frames']],ds.poses_ts)
        np.testing.assert_allclose(ds.val_img_ts,(ds.poses_ts[:-1]+ds.poses_ts[1:])/2,atol=1e-6,rtol=0)
        for name in ['sharp_linear','sharp_direct','graph_20k_linear','graph_20k_direct']:
            head,mode=name.rsplit('_',1)
            dest=folder/name
            (dest/'est').mkdir(exist_ok=True,parents=True)
            cp=BASE/s/(head+'.pt')
            st=torch.load(cp,map_location='cpu',weights_only=True)
            assert st['frames']==cohort['train_frames']
            cloud={k:v.cuda() for k,v in st['cloud'].items()}
            gray=cloud['gray'].reshape(-1,1)
            # Preserve EPF's linear gray, positive scales and opacities in upstream parameterization.
            rgb=gray.expand(-1,3).contiguous()
            runner.splats=dict(means=cloud['centers'],quats=cloud['quats'],scales=cloud['scales'].log(),
                  opacities=cloud['opacity'].flatten().logit(),sh0=inc.rgb_to_sh(rgb)[:,None],shN=rgb.new_empty((len(rgb),0,3)))
            assert torch.allclose(runner.splats['opacities'].sigmoid(),cloud['opacity'].flatten(),atol=1e-7)
            assert st['program']==sha(ROOT/'scripts/dense_replica_maps.py') and len(st['poses'])==99
            ctrl=inc.pp.from_matrix(st['poses'][::2].contiguous(),ltype=inc.pp.SE3_type,atol=1e-4,rtol=1e-4).Log()
            rows=[]
            for i,t in zip(ds.val_img_idx,ds.val_img_ts,strict=True):
                view=runner.get_poses_lie(ctrl,ds.poses_ts,t,mode='linear').matrix().unsqueeze(0).cuda()
                if mode=='direct':
                    view=st['poses'][2*len(rows)+1][None].cuda()
                img=runner.rasterize_splats(camtoworlds=view,render_mode='RGB')['image']
                assert torch.isfinite(img).all()
                path=dest/'est'/f'f{i}_{t:07.3f}s.jpg'
                inc.imageio.imwrite(path,inc.to8b(img.detach().cpu().numpy()))
                assert sha(folder/f'loader{gpu}/img_eval/gt'/path.name)==sha(INC/s/'event_only/img_eval/gt'/path.name)
                rows.append(dict(frame=i,timestamp_s=t,query_c2w=view[0].tolist(),jpeg_sha256=sha(path)))
            evidence=dict(revision=REV,head=st['head'],file=sha(cp),program=sha(Path(__file__)),
                 K=ds.K.tolist(),background=cfg['mapping']['background'],source=st['poses'][::2].tolist(),mode=mode,rows=rows)
            (dest/'render.json').write_text(json.dumps(evidence)+'\n')
            print('rendered',s,name,len(rows))
        del runner,ds

if __name__=='__main__':run(int(sys.argv[1]))
