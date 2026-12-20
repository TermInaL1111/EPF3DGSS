"""Offline reference. No learned features, no target depth. Use the same 8 gray views and GT depth grid."""
from transfer_pose_test import *
@torch.inference_mode()
def splat(src,depth,poses,k,q):
    h,w=src.shape[-2:]
    zz=F.interpolate(depth[:,None],(h,w),mode='nearest-exact')[:,0].flatten(1)
    v,u=torch.meshgrid(torch.arange(h,device=k.device),torch.arange(w,device=k.device),indexing='ij')
    pix=torch.stack([u+.5,v+.5,torch.ones_like(u)],-1).reshape(-1,3)
    xyz=zz[...,None]*(pix@k.inverse().T)
    world=(xyz@poses[:,:3,:3].transpose(1,2)+poses[:,None,:3,3]).reshape(-1,3)
    vals=src.flatten()
    images=[];covers=[]
    for view in q:
        cam=(world-view[:3,3])@view[:3,:3]
        uv=cam@k.T
        z=uv[:,2].contiguous()
        xy=uv[:,:2]/z[:,None].clamp_min(1e-6)-.5
        a=xy.floor()
        dist=xy-a
        x,y=a.long().unbind(1)
        def samples():
            dx,dy=dist.unbind(1)
            for j in (0,1):
                for i in (0,1):
                    xx,yy=x+i,y+j
                    wt=(dx if i else 1-dx)*(dy if j else 1-dy)
                    ok=(z>0)&(xx>=0)&(xx<w)&(yy>=0)&(yy<h)&(wt>.01)
                    yield (yy*w+xx).clamp(0,h*w-1),wt*ok
        front=z.new_full((w*h,),float('inf'))
        for idx,wt in samples():
            front.scatter_reduce_(0,idx,torch.where(wt>0,z,float('inf')),reduce='amin')
        num=z.new_zeros(w*h)
        den=torch.zeros_like(num)
        for idx,wt in samples():
            weight=wt*(z<=front[idx]*1.02)
            num.scatter_add_(0,idx,weight*vals)
            den.scatter_add_(0,idx,weight)
        images.append(torch.where(den>0,num/den.clamp_min(1e-9),.5).reshape(h,w))
        covers.append((den>0).float().mean())
    return torch.stack(images),float(torch.stack(covers).mean())
@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    lp=PerceptualMetrics('cuda')
    plan=read(PLAN)['native']
    dst=DOC/'pose_project.json'
    sha=digest(Path(__file__))
    data=read(dst) if dst.exists() else dict(code=sha,rows=[])
    assert data['code']==sha
    todo=plan[len(data['rows']):]
    for item,batch in zip(todo,DataLoader(Views(todo),batch_size=None,num_workers=2),strict=True):
        v,ct,k,y=prepare(batch,item)
        d,track,_=truth(item,k.new_ones((378,504)))
        src=track[::2]
        mid=queries(dict(fitted_c2w=src[None],metric_scale=1.))
        if not data['rows']:
            probe,cov=splat(y['src'][:1],d[:1],src[:1],y['ks'],src[:1])
            assert cov>.9999 and float((probe-y['src'][:1]).abs().mean())<1e-4
        row=dict(scene=item[0],i=item[1])
        for tag,q in [('mid',mid),('exact',track[1::2])]:
            imgs,cov=splat(y['src'],d,src,y['ks'],q)
            row[tag]=dict(cov=cov,**quality(imgs,y['interior'],lp))
        data['rows'].append(row)
        write(dst,data)
        print(len(data['rows']),row['exact'],flush=True)
if __name__=='__main__':run()
