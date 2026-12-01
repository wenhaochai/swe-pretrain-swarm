"""Fresh-process eager CPU memory, operator and full MuonH equivalence test."""
import hashlib,json,resource,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from head_update import adamh
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import train as ref
arm,mode=sys.argv[2:4];assert arm in ('reference','buffer');torch.set_num_threads(1);torch.manual_seed(5354)
fn=ref._adamh if arm=='reference' else adamh

def digest(ts):
    h=hashlib.sha256()
    for t in ts: h.update(memoryview(t.detach().contiguous().numpy()).cast('B'))
    return h.hexdigest()

if mode=='head':
    shape=(128256,512);W=torch.randn(shape); g=torch.randn(shape);mu=torch.zeros_like(W);nu=torch.zeros_like(W); before=digest([g]); ts=[]
    init=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    for t in range(1,5):
        lr=torch.tensor(.006);bc1=torch.tensor(1-.9**t);bc2=torch.tensor(1-.98**t)
        s=time.perf_counter();fn(W,g,mu,nu,lr,.9,.98,bc1,bc2,1e-20);ts.append(time.perf_counter()-s)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024; assert before==digest([g]);print(json.dumps(dict(arm=arm,state=digest([W,mu,nu]),seconds=ts,median=statistics.median(ts[1:]),base_MiB=init,peak_MiB=peak)));sys.exit()
assert mode=='training';ref._adamh_c=fn;M=ref.M
cfg=dict(M.CONFIG,hidden=64,vocab=2048,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
n=M.Inkling2Mini(cfg);n.init_weights(53);opt=ref.MuonH(n);rows=torch.randint(2048,(12,65));cu=torch.tensor([0,17,64],dtype=torch.int32);w=torch.ones(64);w[16]=0;gw=torch.empty_like(n.lm_head.weight);ts=[];losses=[];states=[]
for i,row in enumerate(rows):
    s=time.perf_counter();n.zero_grad(set_to_none=True);h=n.hidden(row[:-1],cu,47);loss=ref.ChunkedCE.apply(h,n.lm_head.weight,row[1:],w,17,gw);loss.backward();n.lm_head.weight.grad=gw;opt.step(.006,.002);ts.append(time.perf_counter()-s);losses.append(loss.item());states.append(digest([n.lm_head.weight,opt.h_mu,opt.h_nu]))
print(json.dumps(dict(arm=arm,losses=losses,steps_s=1/statistics.median(ts[1:]),state=digest(n.state_dict().values()),head_states=states)))
