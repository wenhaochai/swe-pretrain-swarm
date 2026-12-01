"""Adjacent order-balanced full updates: native/unit-scale and native/native."""
from functools import partial
from pathlib import Path
import json,statistics,sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from check_deferred_ddp import digest
from paired_ce import ce_chunk

seed=5343;T=258;torch.set_num_threads(1);native=P.M._full_attn_pre
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
data=np.memmap('/data/train/tokens.bin',np.uint32,'r');offsets=np.random.default_rng(seed).integers(len(data)-T+1,size=10)

def paired(treatment):
    models=[];opts=[];times=[];losses=[]
    for _ in range(2):
        torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);m.fn=ce_chunk;m.check=None;models.append(m);opts.append(P.MuonH(m.net))
    fns=(native,partial(native,unit_scale_floor=c['log_scaling_n_floor']) if treatment else native)
    for i,o in enumerate(offsets):
        ids=torch.from_numpy(data[o:o+T].astype(np.int64))[None];cu,mx=P.M.doc_boundaries(ids);dt=[None,None];loss=[None,None]
        for k in ((1,0) if i%2 else (0,1)):
            m=models[k];P.M._FULL_PRE=fns[k];w=time.perf_counter();p=time.process_time();m.zero_grad(set_to_none=True);l=m(ids,cu,mx);l.backward();opts[k].step(.006,.002);dt[k]=(time.perf_counter()-w,time.process_time()-p);loss[k]=l.item()
        assert loss[0]==loss[1];losses.append(loss[0]);times.append(dt)
    states=[(digest(m.state_dict()),digest(opt.state_dict())) for m,opt in zip(models,opts)];assert states[0]==states[1]
    result={}
    for j,name in enumerate(('wall','process')):
        ratios=[a[j]/b[j] for a,b in times[2:]];result[name]=dict(median=statistics.median(ratios),wins=sum(r>1 for r in ratios),ratio_of_totals=sum(t[0][j] for t in times[2:])/sum(t[1][j] for t in times[2:]),pairs=ratios)
    print(json.dumps(dict(treatment=treatment,stats=result,states=states[0])),flush=True);return losses,states[0]

assert paired(True)==paired(False)
