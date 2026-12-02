#!/usr/bin/env python3
"""timeout 2h python -IB /absolute/path/run.py {freeze,run}; aggregates only."""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'ink1p-native-diversity'
spec = importlib.util.spec_from_file_location('prior', PRIOR/'run.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
a = prior.a
base, stage, torch, np = a.base, a.stage, a.torch, a.np
seeds = a.load(HERE/'plan.json')['seeds']
T, STEPS, ARMS = 512, 110, ('native', 'fresh')
FILES = [HERE/'plan.json', HERE/'run.py', PRIOR/'run.py', Path(a.__file__), Path(stage.__file__),
         Path(base.__file__), Path(stage.IM.__file__), Path(stage.IM.__file__).with_name('train.py')]
recipe = a.digest(b''.join(bytes.fromhex(a.digest(p.read_bytes())) for p in FILES))
MANIFEST = HERE/'manifest.json'
ROWS = HERE/'aggregate_rows'
ORIG = FRESH = AUDIT = None


def put(h, *objects):
    for x in objects:
        if isinstance(x, torch.Tensor): x = x.numpy()
        if isinstance(x, np.ndarray): x = x.tobytes()
        if not isinstance(x, bytes): x = str(x).encode()
        h.update(len(x).to_bytes(8, 'big') + x)


def hashof(*xs):
    h = hashlib.sha256(); put(h, *xs); return h.hexdigest()


def panel_for(held, tok, seed):
    panel, coverage = {}, []
    for r in held:
        candidates, used = [], set()
        for c, raw in enumerate(ORIG[r]):
            for i,w in enumerate(base.pack_eval_windows([raw], tok, T, 32)):
                key = hashof(w[0])
                if key not in used:
                    used.add(key)
                    rank = hashof('native-transfer-t512-panel',seed,r,c,i)
                    candidates.append((rank,w))
        rid = hashof(r)
        ws = [v for _,v in sorted(candidates, key=lambda p:p[0])[:2]] if len(candidates)>=2 else []
        if ws: panel[rid] = ws
        assert all(ids.shape==(T,) and mask.shape==(T-1,) and n>=48 and mask.sum()>0 for ids,mask,n in ws)
        coverage.append(dict(repo=rid,candidates=len(used),windows=len(ws),arg_bytes=sum(n for _,_,n in ws),
                             masked_targets=sum(int(w[1].sum()) for w in ws),
                             content_sha256=hashof(*(x for w in ws for x in w))))
    assert len(held)==24 and len(panel)>=22
    return panel, coverage


def rich(w): return ((w[:,1:]>1).sum(1)>=32).nonzero().flatten()


def prepare(seed):
    # Reuse exact native dataset constructor; independently reconstruct original
    # split and check the actual fit inputs by ordered identity before BPE sees them.
    names = sorted(ORIG); np.random.default_rng(seed).shuffle(names)
    held,seen = names[:24], names[24:]
    assert len(seen)==72 and len({a.canon(r) for r in names})==96
    expected = [raw for r in seen for raw in ([ORIG[r][0]] + (ORIG[r][2:] if len(ORIG[r])>1 else [ORIG[r][0]]))]
    assert not {a.digest(raw) for raw in expected}.intersection(a.digest(raw) for r in held for raw in ORIG[r])
    fitted=[]; orig_fit=base.FastByteBPE.fit
    def fit(raws,target_vocab):
        assert target_vocab==3072 and list(map(id,raws))==list(map(id,expected))
        tok=orig_fit(raws,target_vocab); fitted.append(tok); return tok
    with patch.object(base.FastByteBPE,'fit',side_effect=fit): ds=base.build_seed_dataset(ORIG,seed,T)
    tok,=fitted
    ds['rich_idx']=rich(ds['train_w'])
    assert ds['vocab']==3072 and ds['n_unseen_repos']==24 and ds['n_seen_repos']==72
    panel,cov=panel_for(held,tok,seed)
    ids,weights=[],[]
    for raw in FRESH:
        v,s=tok.encode_with_spans(raw)
        prefix=np.r_[0,np.cumsum(base.find_tool_arg_byte_mask(raw))]
        w=np.where(prefix[s[:,1]]>prefix[s[:,0]],2.,.35).astype(np.float32)
        ids.append(v); weights.append(w)
    def pack(xs):
        v=np.concatenate(xs); return torch.from_numpy(v[:len(v)//T*T].reshape(-1,T))
    fv,fw=pack(ids),pack(weights); fi=rich(fw).numpy()
    assert min(len(fi),len(ds['rich_idx']))>=STEPS
    info=dict(seed=seed,fit_crops=len(expected),fit_sha256=hashof(*expected),
              bpe_sha256=hashof(tok.tok.to_str()),native_pool=len(ds['all_idx']),native_rich=len(ds['rich_idx']),
              fresh_pool=len(fv),fresh_rich=len(fi),native_sha256=hashof(ds['train_ids'],ds['train_w'],ds['rich_idx']),
              fresh_sha256=hashof(fv,fw,fi),panel_repos=len(panel),panel_windows=2*len(panel),
              panel_arg_bytes=sum(c['arg_bytes'] for c in cov),panel_sha256=hashof(json.dumps(cov,sort_keys=True)),coverage=cov)
    return ds,(fv,fw,fi),panel,info


class Trace:
    def __init__(self,ds,fpool,arm):
        self.ds,self.pool,self.arm=ds,fpool,arm
        self.rng=np.random.default_rng(ds['seed']+54321)
        self.draws,self.five,self.actual=(hashlib.sha256() for _ in range(3))
        self.arg=self.eligible=self.steps=self.slot_arg=self.all_rich=0
        self.unique=set(); self.seq=set(); self.first=set()
    def observe(self,idx,ids,w):
        ds=self.ds; batch=idx.tolist()
        assert ids.shape==w.shape==(6,T) and ((w[:4,1:]>1).sum(1)>=32).all()
        put(self.draws,idx); self.all_rich+=int(((w[4:,1:]>1).sum(1)>=32).sum())
        actual=[('native',i) for i in batch]
        if self.arm=='fresh':
            fv,fw,fi=self.pool; j=int(self.rng.choice(fi)); actual[0]=('fresh',j)
            ids[0].copy_(fv[j]); w[0].copy_(fw[j])
        assert ((w[0,1:]>1).sum()>=32).item()
        ok=ids[:,:-1]!=ds['eos_id']; arg=(w[:,1:]>1)&ok
        put(self.five,idx[1:],ids[1:],ids[1:,1:],w[1:,1:],ok[1:]); put(self.actual,ids,w)
        self.arg+=int(arg.sum()); self.slot_arg+=int(arg[0].sum()); self.eligible+=int(ok.sum())
        self.steps+=1; self.first.add(actual[0]); self.unique.update(actual); self.seq.update(hashof(i) for i in ids)
    def stats(self):
        assert self.steps==STEPS and 0<self.arg<self.eligible<=6*STEPS*(T-1)
        return dict(planned_draws_sha256=self.draws.hexdigest(),five_sha256=self.five.hexdigest(),actual_sha256=self.actual.hexdigest(),
                    updates=self.steps,input_tokens=self.steps*6*T,shifted_targets=self.steps*6*(T-1),eligible_targets=self.eligible,
                    arg_targets=self.arg,slot_arg_targets=self.slot_arg,unique_slot0=len(self.first),unique_windows=len(self.unique),
                    unique_sequences=len(self.seq),all_draws_rich=self.all_rich,fresh_draws=self.steps if self.arm=='fresh' else 0)


def freeze(seed):
    ds,fpool,_,info=prepare(seed)
    traces={arm:Trace(ds,fpool,arm) for arm in ARMS}
    rng=np.random.default_rng(seed+12345)
    for _ in range(STEPS):
        idx=np.r_[rng.choice(ds['rich_idx'].numpy(),4,replace=False),rng.choice(ds['all_idx'].numpy(),2,replace=False)]
        for trace in traces.values(): trace.observe(idx,ds['train_ids'][idx],ds['train_w'][idx])
    info['expected']={arm:t.stats() for arm,t in traces.items()}
    for k in ('five_sha256','planned_draws_sha256','updates','input_tokens','shifted_targets','all_draws_rich'):
        assert info['expected']['fresh'][k]==info['expected']['native'][k]
    assert info['expected']['fresh']['actual_sha256']!=info['expected']['native']['actual_sha256']
    return info


def rowpath(seed,arm): return ROWS/f'{seed}-{arm}.json'


def verify(row,info,arm):
    assert (row['recipe'],row['seed'],row['arm'])==(recipe,info['seed'],arm)
    assert row['panel_sha256']==info['panel_sha256'] and row['trace']==info['expected'][arm]
    assert row['params']==1079040 and row['causal_diff']==row['stateless_diff']==0
    assert len(row['initial_sha256'])==64 and all(math.isfinite(v) for v in row['bpb'].values())
    coverage=[c for c in info['coverage'] if c['windows']]
    vals=[row['repo_bpb'][c['repo']] for c in coverage]
    assert len(vals)==len(row['repo_bpb'])==info['panel_repos']
    assert row['bpb']==dict(equal_repo=fmean(vals),pooled_byte=math.fsum(v*c['arg_bytes'] for v,c in zip(vals,coverage))/info['panel_arg_bytes'])


def trial(task):
    seed,arm=task; locked=a.load(MANIFEST)['folds'][str(seed)]
    ds,fpool,panel,info=prepare(seed)
    assert info=={k:v for k,v in locked.items() if k!='expected'}
    trace=Trace(ds,fpool,arm); initial=[]; models=[]; updates=0
    opt=stage.MuonH
    def capture(model):
        assert model.c['seq_len']==T and all(b.window==b.rel_ext==32 for b in model.layers)
        h=hashlib.sha256()
        for k,v in model.state_dict().items():
            assert v.device.type=='cpu'; put(h,k,str(v.dtype),str(list(v.shape)),v.detach().contiguous())
        initial.append(h.hexdigest()); models.append(model)
        if arm=='fresh': assert initial[0]==a.load(rowpath(seed,'native'))['initial_sha256']
        return opt(model)
    def after(step,m):
        nonlocal updates
        updates+=1; assert updates==step and m is models[0]
        if step==STEPS: assert trace.stats()==locked['expected'][arm]
    with patch.object(stage,'MuonH',side_effect=capture):
        out=stage.run_stage7_worker((a.h.CTRL,a.h.ARMS[a.h.CTRL],ds),after_update=after,observe_batch=trace.observe)
    assert updates==STEPS and len(initial)==1 and math.isfinite(out['step0_loss'])
    scores={r:stage.eval_tool_args_bpb(models[0],ws,ds['bos_id'],ds['eos_id']) for r,ws in panel.items()}
    row=dict(recipe=recipe,seed=seed,arm=arm,initial_sha256=initial[0],panel_sha256=info['panel_sha256'],trace=trace.stats(),
             params=out['phys_params'],causal_diff=out['causal_diff'],stateless_diff=out['stateless_diff'],repo_bpb=scores,
             bpb=dict(equal_repo=fmean(scores.values()),pooled_byte=math.fsum(scores[r]*sum(w[2] for w in ws) for r,ws in panel.items())/info['panel_arg_bytes']))
    verify(row,locked,arm); a.save(rowpath(seed,arm),row); print(seed,arm,'verified',flush=True)


def threads():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1


def map2(fn,tasks):
    if not tasks: return []
    with mp.get_context('fork').Pool(2,initializer=threads,maxtasksperchild=1) as pool:
        return pool.map_async(fn,tasks,chunksize=1).get(timeout=6900)


def publish(path,x):
    if path.exists(): assert a.load(path)==x
    else: a.save(path,x)


def main():
    global ORIG,FRESH,AUDIT
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['freeze','run']); args=p.parse_args()
    if not __debug__: raise RuntimeError('assertions required')
    ORIG=stage.load_repo_grouped_sessions(96,3); FRESH,AUDIT=prior.select(ORIG)
    assert all(AUDIT==a.load(PRIOR/'aggregate_rows'/f'{s}-fresh.json')['fresh_audit'] for s in seeds)
    header=dict(recipe=recipe,torch=str(torch.__version__),numpy=np.__version__,fresh_audit=AUDIT,fresh_order_sha256=hashof(*FRESH))
    if args.mode=='freeze':
        folds=map2(freeze,seeds); publish(MANIFEST,dict(**header,folds={str(f['seed']):f for f in folds})); return
    m=a.load(MANIFEST); assert header=={k:v for k,v in m.items() if k!='folds'}
    ROWS.mkdir(exist_ok=True); rows={}
    for arm in ARMS:
        map2(trial,[(s,arm) for s in seeds if not rowpath(s,arm).exists()])
        for s in seeds:
            row=a.load(rowpath(s,arm)); verify(row,m['folds'][str(s)],arm); rows[s,arm]=row
            assert row['initial_sha256']==rows[s,'native']['initial_sha256']
    means={arm:{k:fmean(rows[s,arm]['bpb'][k] for s in seeds) for k in a.metrics} for arm in ARMS}
    pairs={str(s):{k:rows[s,'fresh']['bpb'][k]-rows[s,'native']['bpb'][k] for k in a.metrics} for s in seeds}
    delta={k:fmean(v[k] for v in pairs.values()) for k in a.metrics}
    publish(HERE/'results.json',dict(recipe=recipe,manifest_sha256=a.digest(MANIFEST.read_bytes()),mean_bpb=means,fresh_minus_native=pairs,
                                    mean_delta=delta,success=all(v['equal_repo']<0 for v in pairs.values()) and delta['pooled_byte']<=0,
                                    scope='Same-context T512 paired CPU proxy; overlapping folds. Not a between-context effect, official score or exact T128 replication.'))

if __name__=='__main__': main()
