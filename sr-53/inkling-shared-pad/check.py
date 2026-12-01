"""Eager CPU operator and end-to-end optimizer replay; synthetic inputs only."""
import hashlib, json, statistics, sys, time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shared_pad import static_sconv
sys.path.insert(0,sys.argv[1]);sys.path.append('/task')
import train as ref
M=ref.M; torch.set_num_threads(1); torch.manual_seed(5336)
base=M.static_sconv; funcs=(base,static_sconv); order=(1,0) if int(sys.argv[2]) else (0,1)
for n,c in ((1,4),(2,8),(3,8),(5,32),(97,64),(2048,512)):
    for dtype in (torch.float32,torch.bfloat16):
        x=torch.randn(n,c).to(dtype).requires_grad_(); w=torch.randn(4,1,c,requires_grad=True); g=torch.randn_like(x)
        seg=torch.arange(n)//7; masks=[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
        def run(f):
            y=f(x,w,*masks); grads=torch.autograd.grad(y,(x,w),g);return y.detach(),*grads
        a,b=[run(f) for f in funcs]; diff=[(u.float()-v.float()).abs().max().item() for u,v in zip(a,b)];ne=[(u!=v).sum().item() for u,v in zip(a,b)]
        print('op',n,c,str(dtype),'maxdiff out/dx/dw',diff,'unequal',ne,flush=True)
        if n==2048 and dtype==torch.bfloat16:
            for backward in (False,True):
                times=[[],[]]
                for rep in range(10):
                    for k in order if rep%2==0 else order[::-1]:
                        start=time.perf_counter()
                        if backward: run(funcs[k])
                        else:
                            with torch.no_grad(): funcs[k](x,w,*masks)
                        times[k].append(time.perf_counter()-start)
                print('op ms',backward,[1000*statistics.median(z) for z in times],flush=True)

cfg=dict(M.CONFIG,hidden=64,vocab=2048,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
rows=torch.randint(2048,(10,65)); cu=torch.tensor([0,5,27,64],dtype=torch.int32); weights=torch.ones(64);weights[[4,26,63]]=0

def train(f):
    M.static_sconv=f; net=M.Inkling2Mini(cfg);net.init_weights(53);opt=torch.optim.SGD(net.parameters(),lr=.003); gw=torch.empty_like(net.lm_head.weight);losses=[];tim=[]
    for row in rows:
        t=time.perf_counter();opt.zero_grad(set_to_none=True);h=net.hidden(row[:-1],cu,37);loss=ref.ChunkedCE.apply(h,net.lm_head.weight,row[1:],weights,17,gw);loss.backward();net.lm_head.weight.grad=gw;opt.step();losses.append(loss.item());tim.append(time.perf_counter()-t)
    return losses,net.state_dict(),1/statistics.median(tim[1:])

r={k:train(funcs[k]) for k in order}; a,b=r[0],r[1]; bad=[k for k in a[1] if not torch.equal(a[1][k],b[1][k])];print(json.dumps(dict(losses_equal=a[0]==b[0],max_loss_diff=max(abs(x-y) for x,y in zip(a[0],b[0])),unequal_tensors=len(bad),total_tensors=len(a[1]),max_parameter_diff=max(((a[1][k]-b[1][k]).abs().max().item() for k in bad),default=0),steps_s=[a[2],b[2]])))
