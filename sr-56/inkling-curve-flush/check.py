import argparse,json,sys,tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from torch.nn import functional as F
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(Path(__file__).resolve().parent),str(a.source.resolve())];from curve_flush import write_curve
import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
c=dict(M.CONFIG,vocab=2048,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2);net=M.Inkling2Mini(c);net.init_weights(a.seed);opt=train.MuonH(net);tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');logs=[];tic=perf_counter();cu=torch.tensor([0,32],dtype=torch.int32)
for i in range(8):
    start=int(rng.integers(len(tok)-33));ids=torch.from_numpy(np.array(tok[start:start+33]%2048,dtype=np.int64));net.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,32);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),ids[1:]);loss.backward();opt.step(.01,.004);logs.append((i+1,perf_counter()-tic,loss.detach()))

def ref(path,recs):
    (path/'train_curve.jsonl').unlink(missing_ok=True)
    for s,t,v in recs:train.NC.log_train_point(path,s,v,train_seconds=t)

def trial(path,recs,arm,save):
    t=perf_counter();(ref,write_curve)[arm](path,recs);flush=perf_counter()-t
    if save:
        torch.save(net.state_dict(),path/'model.pt')
        with (path/'config.json').open('w') as f:json.dump({'model':c},f,indent=1)
        with (path/'summary.json').open('w') as f:json.dump({'steps':len(recs),'train_seconds':recs[-1][1]},f,indent=1)
    return flush,perf_counter()-t

def read_curve(path):
    f=path/'train_curve.jsonl';return f.read_bytes() if f.exists() else None

def pairs(root,recs,save):
    rows=[];out_size=None
    for i in range(6):
        row=[None,None];payload=[None,None]
        for k in ((0,1) if (i+a.seed)%2==0 else (1,0)):
            with tempfile.TemporaryDirectory(dir=root) as d:
                path=Path(d);(path/'train_curve.jsonl').write_text('stale\n');row[k]=trial(path,recs,k,save);payload[k]=read_curve(path)
                if save:
                    sd=torch.load(path/'model.pt',map_location='cpu',weights_only=True);assert sd.keys()==net.state_dict().keys() and all(torch.equal(v,net.state_dict()[n]) for n,v in sd.items());out_size=(path/'model.pt').stat().st_size
        assert payload[0]==payload[1];rows.append(row)
    return dict(records=len(recs),checkpoint_bytes=out_size,wall=rows,flush_ratio=median(x[0]/y[0] for x,y in rows),stage_ratio=median(x[1]/y[1] for x,y in rows))
with tempfile.TemporaryDirectory(dir='/tmp') as d:
    root=Path(d)
    for n in (0,1,511,512,513):
        recs=[(i,0.1255+i/1000,torch.tensor((-0.0,1e-27,-7.5,1e20)[i%4],dtype=torch.float64)) for i in range(n)]
        payload=[]
        for k in (0,1):
            (root/'train_curve.jsonl').write_text('stale\n');trial(root,recs,k,False);payload.append(read_curve(root))
        assert payload[0]==payload[1]
    # Long timing fixture replays observed scalars; it is not a 4959-step training trace.
    long=[(i+1,(i+1)*.1234567,logs[i%len(logs)][2].clone()) for i in range(4959)]
    print(json.dumps(dict(seed=a.seed,losses=[v.item() for _,_,v in logs],short=pairs(root,logs,True),long=pairs(root,long,True))))
