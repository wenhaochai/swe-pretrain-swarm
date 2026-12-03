"""Run with python -IB run.py. CPU-only matched block-visits; no weights persisted."""
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
HERE = Path(__file__).resolve().parent
ABL = HERE.parent / 'inkling2-noloop-hc-xsa-60m/ablation'
sys.path.insert(0, str(ABL))
import verify_stage7_balanced as h

stage = h.stage
torch, np, F = stage.torch, stage.np, stage.F
SEEDS = [101, 202, 303, 404]
load = lambda p: json.loads(p.read_text())


def state_sha(params):
    d = hashlib.sha256()
    for p in params:
        d.update(p.detach().numpy().tobytes())
    return d.hexdigest()


def restrict_opt(opt, model, inactive):
    omit = {id(p) for i in inactive for p in model.layers[i].parameters()}
    cached = (opt.muon,opt.buf,opt.groups,opt.adam_params)
    keep = [i for i,p in enumerate(opt.muon) if id(p) not in omit]
    opt.muon = [opt.muon[i] for i in keep]
    opt.buf = [opt.buf[i] for i in keep]
    opt.groups = {}
    for i,p in enumerate(opt.muon): opt.groups.setdefault(tuple(sorted(p.shape)), []).append(i)
    # Adam's param group stays complete; it skips parameters with grad=None.
    opt.adam_params = [p for p in opt.adam_params if id(p) not in omit]
    return cached


def trial(ds, panel, coverage, arm):
    seed = ds['seed']; torch.manual_seed(seed)
    model=stage.Stage7NoLoopModel(dict(vocab=ds['vocab'], hidden=64, inter=192, layers=18, heads=4,
        kv_heads=2, head_dim=16, seq_len=128, sliding_window_size=32, d_rel=8, rel_extent=32,
        sconv_kernel_size=4,sconv_init_std=.02,loop_start=3,loop_end=3,loop_num_passes=1,loop_gate_rank=8,
        qk_l2_clip_threshold=8.,rel_l2_clip_threshold=5.66,log_scaling_n_floor=32,log_scaling_alpha=.2,
        mlp_gate_softcap=10.,mlp_up_softcap=16.,eps=1e-6,checkpoint_loop=False, **h.ARMS[h.CTRL]))
    model.init_weights(seed); initial=state_sha(model.parameters()); opt=stage.MuonH(model)
    full=model.layers; inserted=[p for b in full[6:12] for p in b.parameters()]; parked=state_sha(inserted)
    fixed = arm in ('fixed_data','fixed_visits')
    steps = {'full':110,'progressive':122,'equal_data':122,'fixed_data':122,'fixed_visits':165}[arm]
    if arm=='progressive' or fixed:
        cached=restrict_opt(opt,model,range(6,12)); model.layers=torch.nn.ModuleList([full[i] for i in (*range(6), *range(12,18))])
    rng=np.random.default_rng(seed+12345); digest=hashlib.sha256(); stream=hashlib.sha256(); unique=set(); visits=glob=eligible=args=0
    first122=None
    losses={}; t0=time.perf_counter(); model.train()
    for step in range(steps):
        if arm=='progressive' and step==36:
            assert all(p.grad is None and p not in opt.adam.state for p in inserted) and state_sha(inserted)==parked
            model.layers=full; opt.muon,opt.buf,opt.groups,opt.adam_params=cached
        idx=np.r_[rng.choice(ds['rich_idx'].numpy(),4,replace=False),rng.choice(ds['all_idx'].numpy(),2,replace=False)]
        ids,w=ds['train_ids'][idx],ds['train_w'][idx]; valid=ids[:,:-1]!=ds['eos_id']; unique.update(idx.tolist())
        for x in (idx,ids.numpy(),w.numpy()): stream.update(x.tobytes())
        if step==121: first122=stream.hexdigest()
        if step<110:
            for x in (idx,ids.numpy(),w.numpy()): digest.update(x.tobytes())
        eligible+=int(valid.sum()); args+=int(((w[:,1:]>1)&valid).sum()); visits+=len(model.layers)
        glob+=sum(not b.is_sliding for b in model.layers)
        cuts=[0]; T=ids.shape[1]
        for j,row in enumerate(ids): cuts.extend(j*T+p+1 for p in (row[:-1]==ds['eos_id']).nonzero().flatten().tolist()); cuts.append((j+1)*T)
        cu=torch.tensor(sorted(set(cuts)),dtype=torch.int32)
        opt.adam.zero_grad(set_to_none=False)
        for p in opt.muon: p.grad=None
        opt.head.grad=None
        hid=model.hidden(ids.flatten(),cu,T).reshape(6,T,-1)
        logits=hid[:,:-1]@model.head_weight().t(); wt=w[:,1:]*valid.float()
        nll=F.cross_entropy(logits.reshape(-1,ds['vocab']),ids[:,1:].reshape(-1),reduction='none').view(6,-1)
        loss=(nll*wt).sum()/wt.sum().clamp(min=1.); loss.backward()
        if step in (0,35,36,steps-1): losses[str(step+1)]=float(loss.detach())
        if step==36 and arm=='progressive': assert all(p.grad is not None and p.grad.isfinite().all() for p in inserted)
        fac=min(1.,(step+1)/10.)*stage.lr_factor(step,steps,decay=.75); opt.step(lr=.016*fac,adam_lr=.007*fac)
    elapsed=time.perf_counter()-t0
    assert visits=={'equal_data':2196,'fixed_data':1464}.get(arm,1980) and glob==visits//6
    if fixed:
        assert len(model.layers)==12 and state_sha(inserted)==parked
        assert all(p.grad is None and p not in opt.adam.state for p in inserted)
    else: assert model.layers is full
    vals=[stage.eval_tool_args_bpb(model,ws,ds['bos_id'],ds['eos_id']) for ws in panel.values()]
    weights=[sum(w[2] for w in ws) for ws in panel.values()]; assert all(map(math.isfinite,vals))
    bpb=dict(equal_repo=fmean(vals), pooled_byte=math.fsum(v*w for v,w in zip(vals,weights))/sum(weights))
    model.eval()
    with torch.no_grad():
        x=ds['unseen_windows'][0][0].clone(); y=ds['unseen_windows'][1][0]; n=len(x); cu=torch.tensor([0,n],dtype=torch.int32)
        def logits(v): return model.hidden(v,cu,n)@model.head_weight().t()
        real=logits(x); logits(y); assert torch.equal(real,logits(x)); x[n//2:]=(x[n//2:]+13)%(ds['vocab']-2)
        assert torch.equal(real[:n//2],logits(x)[:n//2])
    return dict(seed=seed, arm=arm, initial=initial, first122=first122, scored_depth=len(model.layers), first110=digest.hexdigest(), stream=stream.hexdigest(), panel=coverage['panel_sha256'],
                visits=visits,global_visits=glob, steps=steps, tokens=steps*6*T, cpu_wall_seconds=elapsed,
                unique=len(unique), eligible_targets=eligible, arg_targets=args, loss=losses, bpb=bpb,
                causal_check=True, stateless_check=True)


ARMS = ('full','progressive','equal_data')

def main():
    assert __debug__; torch.set_num_threads(1); torch.set_num_interop_threads(1)
    repos=stage.load_repo_grouped_sessions(96,3); rows={}; dst=HERE/'rows'; dst.mkdir(exist_ok=True)
    for seed,order in zip(SEEDS, (ARMS, ARMS[1:]+ARMS[:1], ARMS[2:]+ARMS[:2], ARMS[::-1])):
        ds,panel,_,coverage=h.dataset_and_panel(repos,seed)
        assert coverage==next(c for c in load(ABL/'stage7_balanced_coverage.json')['coverage'] if c['seed']==seed)
        for arm in order:
            path=dst/f'{seed}-{arm}.json'
            if not path.exists():
                row=trial(ds,panel,coverage,arm)
                tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,indent=2)+'\n'); tmp.rename(path)
            row=load(path); assert row['panel']==coverage['panel_sha256'] and (row['seed'],row['arm'])==(seed,arm)
            rows[seed,arm]=row; print(seed,arm,row['bpb'],flush=True)
        f,p,e=[rows[seed,a] for a in ARMS]
        assert all(f[k]==p[k]==e[k] for k in ('initial','first110','panel'))
        assert all(p[k]==e[k] for k in ('stream','tokens','arg_targets','eligible_targets','unique','steps'))
        assert all(f[k]==p[k] for k in ('visits','global_visits'))
    metrics=('equal_repo','pooled_byte')
    delta={a:{s:{k:rows[s,'progressive']['bpb'][k]-rows[s,a]['bpb'][k] for k in metrics} for s in SEEDS} for a in ('full','equal_data')}
    means={a:{k:fmean(v[k] for v in d.values()) for k in metrics} for a,d in delta.items()}
    retain=all(v['equal_repo']<0 for v in delta['full'].values()) and means['full']['pooled_byte']<=0
    (HERE/'results.json').write_text(json.dumps(dict(paired_delta=delta,mean_delta=means,retain=retain),indent=2)+'\n')

if __name__=='__main__': main()
