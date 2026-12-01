"""Isolate one retained CE tile in full optimizer steps; no shared weight casts."""
import hashlib,json,os,statistics,subprocess,sys,time
from pathlib import Path


def trajectory(arm):
    import numpy as np
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
    import model as M
    from optim import MuonH
    from bounded_ce import bounded_ce
    T=514;seed=5319;torch.set_num_threads(1);torch.manual_seed(seed)
    c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
    m=M.Inkling2Mini(c);m.init_weights(seed);opt=MuonH(m);r=np.random.default_rng(seed);data=np.memmap('/data/train/tokens.bin',np.uint32,'r');rows=[]
    for step,o in enumerate(r.integers(len(data)-T+1,size=10)):
        ids=torch.from_numpy(data[o:o+T].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids)
        keep=int(step%2 if step<2 else (step-2)%4 in (1,2));keep=1-keep if arm=='reverse' else keep
        start=time.perf_counter();m.zero_grad(set_to_none=True);x=m.hidden(ids.flatten(),cu,mx);l=bounded_ce(x[:-1],m.lm_head.weight,ids[0,1:],0 if arm=='control' else keep,share_cast=False);l.backward();opt.step(.006,.002);rows.append([keep,time.perf_counter()-start,l.item()])
    digest=hashlib.sha256()
    for v in m.state_dict().values():digest.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    print(json.dumps(dict(rows=rows,digest=digest.hexdigest())))

if len(sys.argv)>1:
    arm=sys.argv[1];assert arm in ('forward','reverse','control');trajectory(arm)
else:
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='');tr=[]
    for arm in ('forward','control','reverse'):
        p=subprocess.check_output([sys.executable,'-I','-B',str(Path(__file__).resolve()),arm],env=env,text=True);tr.append(json.loads(p))
    assert len({x['digest'] for x in tr})==1 and all([r[2] for r in x['rows']]==[r[2] for r in tr[0]['rows']] for x in tr)
    ratios=[]
    for a,b in zip(tr[0]['rows'][2:],tr[2]['rows'][2:]):
        assert a[0]!=b[0];dt={r[0]:r[1] for r in (a,b)};ratios.append(dt[0]/dt[1])
    print(json.dumps(dict(median_s=[[statistics.median(r[1] for r in x['rows'][2:] if r[0]==k) for k in (0,1)] for x in tr],matched_ratios=ratios,median_ratio=statistics.median(ratios),wins=sum(t>1 for t in ratios),final_digest=tr[0]['digest'])))
