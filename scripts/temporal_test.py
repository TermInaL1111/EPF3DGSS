"""CPU tests for packet ordering, projection convention and gradient paths."""
import torch
from temporal_epf import MotionFusion,TemporalPatches,se3,interpolate,project_grid,sample
from indoor_train_1216 import queries

def test_order():
    torch.manual_seed(221)
    v=torch.randn(2,5,480,640)
    for ordered in [False,True]:
        m=TemporalPatches(ordered)
        with torch.no_grad():
            a=m(v)
            b=m(v.flip(1))
            err=[float((x-y).abs().mean()) for x,y in zip(a,b)]
            print('reversal',ordered,err)
            if ordered:assert min(err)>.0001
            else:assert max(err)<1e-6

def test_geometry():
    torch.manual_seed(5)
    n=4
    k=torch.tensor([[250.,0.,251.5],[0.,250.,188.5],[0.,0.,1.]])
    p=se3(torch.randn(n,6)*.05)
    p=torch.linalg.solve(p[:1],p)
    delta=torch.randn(n-1,6)*.02
    for t,target in [(0.,p[:-1]),(1.,p[1:])]:
        torch.testing.assert_close(interpolate(p,delta,t),target,atol=1e-5,rtol=1e-5)
    baseline=queries(dict(fitted_c2w=p[None],metric_scale=1.))
    torch.testing.assert_close(interpolate(p,0*delta),baseline,atol=1e-5,rtol=1e-5)
    d=torch.ones(n,378,504)
    grid,z=project_grid(d,p,p,k)
    img=torch.rand(n,1,30,40)
    torch.testing.assert_close(sample(img,grid),img,atol=2e-5,rtol=1e-5)
    torch.testing.assert_close(z,torch.ones_like(z))
    # A camera moving right must see a stationary surface shift left.
    a=torch.eye(4)[None]
    b=a.clone()
    b[:,0,3]=.1
    warped,_=project_grid(d[:1],a,b,k)
    torch.testing.assert_close((warped-grid[:1])[...,0],torch.full_like(warped[...,0],-50/504))
    model=MotionFusion(True)
    result=model(torch.randn(n,5,480,640),torch.randn(n-1,5,480,640),d,d,p,k,torch.randn(n,96,27,36),'full')
    loss=result['residual'].square().mean()
    loss.backward()
    for key in ('anchor','interval','depth','te'):
        norm=sum(float(v.grad.norm()) for v in getattr(model,key).parameters() if v.grad is not None)
        assert norm>0,norm
        print('appearance gradient',key,norm)

if __name__=='__main__':
    torch.set_num_threads(2)
    test_order()
    test_geometry()
