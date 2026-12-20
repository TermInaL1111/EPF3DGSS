"""Use identical ray predictions for each rotation fit and a paired oracle ablation."""
from train_transfer import *
from transfer_oracle import truth
from known_intrinsics import variants,test
from event_dvlt import load_rgb
from distillation import teacher_final_tokens
from scripts.geometry_dev_1216 import posescore
from evaluate_inceventgs_pair import aligned_scores
from sharp_terms import metric

def raw_prediction(net,v):
    n=len(v)
    states=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tok,pos,_=net.geometry(v[None],v.new_zeros(1,n,32,96,128),steps=16,feature_states=states,image_size=(378,504))
        raw=net.backbone._decode(tok,378,504,1,n,pos)
    return [a[:,net.backbone.patch_start_idx:] for a in states],raw
def relative(p):return torch.linalg.solve(p[:1],p)
def estimate(p,gt):
    m=posescore(p.double().cpu().numpy(),gt.double().cpu().numpy())
    return {k:float(np.sqrt(np.mean(m[key]))*factor) for k,key,factor in [('ate','ate2',100),('rpet','rpet2',100),('rper','rper2',1)]}
def quality(img,target,lp):
    rows,stats,z=aligned_scores(img,(target*255).round().byte(),lambda *args:{})
    return dict(cal=stats['psnr'],ssim=float(np.mean([r['ssim'] for r in rows])),
        lpips=float(lp.vgg_loss(z,target)),direct=float(gray_metrics(img,target)[0].mean()),edge=float(metric(z,target)['edge_f1'].mean()))

def rgb_input(item):
    name,i=item[:2]
    e,s=name.split('/')
    folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/e/'Data_easy'/s/'image_lcam_front'
    arr=np.stack([cv2.resize(cv2.cvtColor(cv2.imread(str(folder/f'{j:06}_lcam_front.png')),cv2.COLOR_BGR2RGB),(504,378),interpolation=cv2.INTER_AREA) for j in range(i,i+15,2)])
    return torch.from_numpy(arr).cuda().float().permute(0,3,1,2)[None]/255

@torch.inference_mode()
def main():
    test()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.60)
    net,models,check,cfg=init_all(['control','sharp'])
    old=models['control'].eval()
    latest=models['sharp'].eval()
    latest.load_state_dict(torch.load(RUN/'formal/sharp/step_020000.pt',weights_only=True,map_location='cpu')['decoder'])
    lp=PerceptualMetrics('cuda')
    teacher=load_rgb(Path('/data/userwj/checkpoints/epf'))
    rows=[]
    plan=read(PLAN)['native']
    dst=DOC/'pose_test.json'
    if dst.exists():
        st=read(dst)
        assert st['code']==digest(Path(__file__))
        rows=st['rows']
    for item,batch in zip(plan[len(rows):],DataLoader(Views(plan[len(rows):]),batch_size=None,num_workers=2),strict=True):
        v,ct,k,y=prepare(batch,item)
        feat,raw=raw_prediction(net,v)
        dep,conf=raw['depth'][0,...,0].float(),raw['depth_conf'][0].float()
        gt,track,_=truth(item,dep)
        src_gt=track[::2]
        # Native valid depths for the matched teacher/student comparison.
        from tartanair_gaussian_data import decode_depth
        e,s=item[0].split('/')
        folder=Path('/data/userwj/datasets/TartanAirV2_extracted')/e/'Data_easy'/s/'depth_lcam_front'
        z=torch.from_numpy(np.stack([cv2.resize(decode_depth(folder/f'{j:06}_lcam_front_depth.png'),(640,480),interpolation=cv2.INTER_NEAREST) for j in range(item[1],item[1]+15,2)])).cuda()
        valid=(z>.1)&(z<=200)&z.isfinite()
        rgb=rgb_input(item)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens=teacher_final_tokens(teacher,rgb,16)
            pos=teacher._get_rope_positions(8,378,504,v.device)
            ref=teacher._decode(tokens,378,504,1,8,pos)
        row=dict(scene=item[0],i=item[1])
        for key,rt in [('teacher',ref),('student',raw)]:
            cameras,ks=variants(rt,k)
            pred=F.interpolate(rt['depth'][0].permute(0,3,1,2).float(),(480,640),mode='bilinear',align_corners=False)[:,0][valid]
            ratio=pred*(z[valid]/pred).median()/z[valid]
            row[key]=dict(absrel=float((ratio-1).abs().mean()),delta=float((torch.maximum(ratio,1/ratio)<1.25).float().mean()),
                fx=float((ks[:,0,0]/k[0,0]-1).abs().mean()),fy=float((ks[:,1,1]/k[1,1]-1).abs().mean()),
                **{tag:estimate(p,y['gt'][:8]) for tag,p in cameras.items()})
        def mid(p):return queries(dict(fitted_c2w=p[None],metric_scale=1.))
        def nvs(pred,q):
            img,_,_=project(pred,q,y['ks'].expand(len(q),3,3))
            return quality(img,y['interior'],lp)
        for key,m in [('graph',old),('sharp',latest)]:
            results={}
            for tag in ('fixed','refit','joint'):
                p=relative(cameras[tag])
                captured=[]
                hook=m.bank.register_forward_pre_hook(lambda b,args:captured.append(args[:2]))
                pred=m(feat,v,ct,dep,conf,p,k)
                hook.remove()
                results[tag]=nvs(pred,mid(p))
            fused,rad=captured[0]
            for name,src,d,poses in [('gray',y['src'][:,None],dep,p),('depth',rad,gt,p),('pose',rad,dep,src_gt),('geo',rad,gt,src_gt),('both',y['src'][:,None],gt,src_gt)]:
                cloud=m.bank(fused,src,d,conf,poses,k)
                if m.complete:
                    shell,_=m.far(fused,src,d,poses,k)
                    for attr in CLOUD:cloud[attr]=torch.cat((cloud[attr],shell[attr]),1)
                results[name]=nvs(cloud,mid(poses))
                if name in ('pose','geo','both'):
                    q=track[1::2]
                    results[name+'_exact']=nvs(cloud,q)
                    # Same true source poses. Change just the translation or just the rotation of the query.
                    if name=='both':
                        for part in ('r','t'):
                            mix=mid(poses).clone()
                            if part=='r':mix[:,:3,:3]=q[:,:3,:3]
                            else:mix[:,:3,3]=q[:,:3,3]
                            results['both_'+part]=nvs(cloud,mix)
            row[key]=results
        diff=torch.linalg.solve(track[1::2],mid(src_gt))
        row['rot_error']=float(torch.rad2deg(torch.acos(((diff[:,:3,:3].diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1))).mean())
        row['trans_error']=float(diff[:,:3,3].norm(dim=-1).mean()*(y['gt'][:8,:3,3].norm()/src_gt[:,:3,3].norm())*100)
        rows.append(row)
        write(dst,dict(code=digest(Path(__file__)),fit=digest(ROOT/'scripts/known_intrinsics.py'),rows=rows))
        print(len(rows),item[:2],row['graph']['joint']['cal'],row['graph']['both_exact']['cal'],flush=True)
    check()
if __name__=='__main__':main()
