"""Time the entire two-head auxiliary substep incl. detached lookup, CE and AdamW."""
import hashlib, importlib.util, itertools, json, sys, time
from pathlib import Path
from statistics import median
import torch

root,patched=map(lambda s:Path(s).resolve(),sys.argv[1:3]);seed=int(sys.argv[3])
for path,digest in [(root/'train.py','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),(root/'cuda_kernels.py','2e917d6846305a7a2fb57a2326487757f337b64197534fa257d253be1822f130'),(patched,'3baf9af27c5481393ac05ddc520a104bc3e1442967dc3df2f8e8133f1deb6b49')]:assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
sys.path[:0]=[str(root),'/task'];import train
sp=importlib.util.spec_from_file_location('candidate',patched);cand=importlib.util.module_from_spec(sp);sp.loader.exec_module(cand)

def same(a,b):
    if torch.is_tensor(a):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

torch.set_num_threads(1);torch.manual_seed(seed);rows=[]
for support in (16,4096):
    # Reduced row cap and independent teacher and CE tables keep the high-diversity control affordable.
    N,K,D,V=4096,768,96,512
    E=torch.randn(4096,D);W=torch.randn(V,D)*D**-.5
    ms=[mod.ToolCallMTPAdapter(D) for mod in (train,cand,train)];ms[0].init_weights(seed)
    for m in ms[1:]:m.load_state_dict(ms[0].state_dict())
    opts=[torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.98),eps=1e-8,weight_decay=.01) for m in ms]
    works=[train.CK.DenseBF16CEWorkspace(K,V,D,torch.device('cpu'),alloc_wgrad=False) for _ in ms];steps=[]
    for i in range(14):
        teacher=torch.randint(support,(N,));targets=teacher%V;h=torch.randn(N,D);specs=[]
        for j in (1,2):
            weights=torch.tensor([0.,.42,.5,1.])[torch.randint(4,(N-j,))];w,idx=torch.topk(weights,K,sorted=False);specs.append((w,idx,w.sum()))
        idx2,idx3=[p[1] for p in specs];refs=[teacher[idx2],teacher[idx3],teacher[idx3+1]]
        if i==0:
            for dt in (torch.float32,torch.bfloat16):
                for use2,use3 in ((True,True),(False,True),(True,False)):
                    result=cand.normalized_teachers(E,teacher,idx2 if use2 else None,idx3 if use3 else None,dt,ms[0].head2.eps)
                    expected=[torch.nn.functional.rms_norm(E[ids],(D,),eps=ms[0].head2.eps).to(dt) for ids in ((refs[:1] if use2 else [])+(refs[1:] if use3 else []))];assert same(result,expected)
        walls=[None]*3;out=[None]*3
        for k in list(itertools.permutations(range(3)))[(i+seed)%6]:
            x=h.clone().requires_grad_();t=time.perf_counter();opts[k].zero_grad(set_to_none=True);loss=[]
            if k==1:teachers=iter(cand.normalized_teachers(E,teacher,idx2,idx3,x.dtype,ms[k].head2.eps))
            for n,(w,idx,den) in zip((2,3),specs):
                hh=x.index_select(0,idx);head=getattr(ms[k],'head'+str(n))
                if k==1:z=head(hh,*[next(teachers) for _ in range(n-1)],pre_normalized=True)
                else:z=head(hh,*[E.index_select(0,teacher.index_select(0,idx+j)) for j in range(n-1)])
                loss.append(train.CK.FusedDenseBF16CE.apply(z,W,targets.index_select(0,idx+n-1),w,torch.zeros_like(w),den,None,8.,works[k],None,None,None,None,0.,False))
            (.12*loss[0]+.06*loss[1]).backward();opts[k].step();walls[k]=time.perf_counter()-t;out[k]=(x.grad,[v.detach() for v in loss])
        for k in (1,2):
            assert same(out[0],out[k]) and same(ms[0].state_dict(),ms[k].state_dict()) and same(opts[0].state_dict(),opts[k].state_dict()) and same([p.grad for p in ms[0].parameters()],[p.grad for p in ms[k].parameters()])
        steps.append(dict(walls=walls,unique=torch.cat(refs).unique().numel()))
    rows.append(dict(support=support,steps=steps,ratios=[median(r['walls'][k]/r['walls'][1] for r in steps[2:]) for k in (0,2)]))
print(json.dumps(dict(seed=seed,rows=rows),indent=2))
