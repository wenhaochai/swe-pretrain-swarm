"""Double final gain adaptive LR, preserve decay factor, start at standard parameters."""
import hashlib
import inspect
import json
import math
import os
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
WS = HOME.parent
REF = WS/'hydra-repotransfer46'
SHIFT = WS/'hydra-headshift46'
HALF = WS/'hydra-headhalf46'
PROD = WS/'inkling2-hydra-preflightfix46/optim_zero1.py'
PDIG = 'ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
HDIG = {46211:'9775255c15aa427490a14e56ee27be2a3e89fa69357bfc46805eb7ba7e68e836',46212:'526454bf3108f0ee70b2e26cfebe506586a7c0a3bdbd36db5b61dd961842cf58'}
BASE = WS/'hydra-headradius46'
BDIG = 'ea7c27cab648780efade0bcfe42119c33214d6b41b9a5bf6625e5a23e78e1769'
CDIG = {46211:'be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35',46212:'64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d'}
AGES = (0,32,96,256)
LR = .02  # fixed production base coefficient; no width scaling or schedule
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
def hfile(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def runner_hash(): return hashlib.sha256(Path(__file__).read_bytes().split(b'\n# END RUNNER\n')[0]).hexdigest()

def run():
    global seed, m
    seed = int(sys.argv[2]); cpu = {46211:27,46212:28}[seed]
    assert os.sched_getaffinity(0)=={cpu} and len(sys.argv)==3
    # Execute only pinned setup and scoring definitions, not archived training loops.
    half = HALF/'run.py'; assert hfile(half)=='1c3256727c4db41379d1d87693452f0189e43d7b6c186e64c775f46233b1a8ef'
    src = half.read_text()
    exec(compile(src[src.index('shift=SHIFT'):src.index('r=dict(seed')],str(half),'exec'),globals())
    exec(compile(src[src.index('inherit(text[text.index(\'@torch.inference_mode()'):src.index('\nfor step in range(257):')],str(half),'exec'),globals())
    assert hfile(PROD)==PDIG and hfile(HALF/f'{seed}.json')==HDIG[seed]
    hh=json.loads((HALF/f'{seed}.json').read_bytes()); assert hh['counts']==counts
    spec=importlib.util.spec_from_file_location('pinned_optimizer',PROD); prod=importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)
    defaults=inspect.signature(prod.ShardedInklingMuonH).parameters
    b1,b2,eps,mgn=[defaults[key].default for key in ('beta1','beta2','eps','max_grad_norm')]
    assert (b1,b2,eps,mgn)==(.9,.98,1e-20,1.)
    sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B)); probe=x[sched[0]]
    r=dict(seed=seed,cpu=cpu,runner=runner_hash(),prod=PDIG,archive=hfile(archive),half=HDIG[seed],schedule=hashlib.sha256(sched.astype('<i8').tobytes()).hexdigest(),counts=counts,arms={})
    assert hfile(BASE/'check.py')==BDIG and hfile(BASE/f'{seed}.json')==CDIG[seed]
    control=json.loads((BASE/f'{seed}.json').read_bytes()); assert r['schedule']==control['schedule'] and counts==control['counts']
    r.update(baseline_runner=BDIG, control=CDIG[seed])
    arm='gainlr'
    m=build(False,seed); m.use_hydramem=True; head=m.lm_head.weight; proj=m.memory.ngram_proj.weight
    assert head.requires_grad and head.dtype==torch.float32 and head.shape==(2048,32) and head.data_ptr()!=m.embed.weight.data_ptr() and torch.equal(head,(m.embed.weight*32)/math.sqrt(32))
    with torch.no_grad():
        # This second model is an initialization oracle only. No control optimizer or updates.
        oracle=build(False,seed); oracle.use_hydramem=True; oracle.eval(); m.eval()
        baseline=dict(oracle.named_parameters()); params=dict(m.named_parameters()); assert params.keys()==baseline.keys()
        assert all(torch.equal(p,baseline[k]) for k,p in params.items()) and torch.equal(m.norm,torch.ones_like(m.norm))
        assert m.norm.shape==(32,) and m.norm.requires_grad
        # No parameter initialization changes.
        # Check every vocabulary logit, including sign bits on floating-point zeros.
        def match(seq):
            z=logits(m,seq); v=logits(oracle,seq)
            assert torch.isfinite(z).all() and torch.equal(z.contiguous().view(torch.int32),v.contiguous().view(torch.int32))
            return z
        match(probe)
        for docs in panels.values():
            for seq,_,_ in docs: match(torch.from_numpy(seq)[None,:-1])
        del oracle,baseline,params
    rest=[p for p in m.parameters() if p is not head]; opt=torch.optim.AdamW([dict(params=[p for p in rest if p is not proj and p is not m.norm]),dict(params=[m.norm],lr=.004,weight_decay=.005),dict(params=[proj],lr=.002*.5/math.sqrt(160))],lr=.002,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
    assert opt.param_groups[1]['params'][0] is m.norm and .004*.005==.002*.01
    assert sorted(id(p) for group in opt.param_groups for p in group['params'])==sorted(map(id,rest))
    assert not opt.state and len(rest)+1==len(list(m.parameters()))
    mu=torch.zeros_like(head); nu=torch.zeros_like(head); scalar=torch.tensor; lr=scalar(LR); w0=head.detach().double().clone(); radius=w0.norm().item()
    drift=motion=abs_move=error=mu_err=nu_err=0.; clipped=0; clip_min=1.; trace={}; r['arms'][arm]=trace
    rest_clip_count=0
    for step in range(257):
        if step:
            m.train(); m.zero_grad(set_to_none=True); batch=sched[step-1]; weights=weight[batch]; loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); obj=(weights*loss).sum()/weights.sum(); assert torch.isfinite(obj); obj.backward()
            with torch.no_grad():
                g=head.grad; gn=g.float().square().sum().sqrt(); clip=(mgn/gn.clamp(min=1e-12)).clamp(max=1); assert torch.isfinite(gn); clipped+=int(clip<1); clip_min=min(clip_min,float(clip)); before=head.double(); bc1=1-b1**step; bc2=1-b2**step
                # Independent direct one-step oracle from pre-step state, in double precision.
                gd=g.double()*min(1.,mgn/max(g.double().norm().item(),1e-12)); md=b1*mu.double()+(1-b1)*gd; vd=b2*nu.double()+(1-b2)*gd.square(); ud=(md/bc1)/((vd/bc2).sqrt()+eps); candidate=before-LR*before.norm()*ud/ud.norm(); expected=candidate*(before.norm()/candidate.norm())
                u,sc=prod._adamh_sharded_part1(head,g,mu,nu,clip,b1,scalar(1-b2),scalar(bc1),scalar(bc2),eps)
                act=prod._adamh_sharded_part2(head,u,sc,lr,torch.float32); assert torch.equal(act,head)
                assert all(torch.isfinite(v).all() for v in (md,vd,expected,mu,nu,head)) and md.norm()>0 and vd.norm()>0
                now=head.double(); abs_move=(now-before).norm().item(); motion=abs_move/before.norm().item(); drift=max(drift,abs(now.norm().item()/radius-1)); error=max(error,(now-expected).norm().item()/abs_move); mu_err=max(mu_err,(mu.double()-md).norm().item()/md.norm().item()); nu_err=max(nu_err,(nu.double()-vd).norm().item()/vd.norm().item()); assert drift<1e-5 and error<2e-5 and mu_err<1e-5 and nu_err<1e-5
            rest_norm = torch.nn.utils.clip_grad_norm_(rest,1.); assert torch.isfinite(rest_norm)
            rest_clip_count += int(rest_norm>1); opt.step()
        if step in AGES:
            causal(m); scores={k:evaluate(docs) for k,docs in panels.items()}; assert not s._DEV_EVENTS
            if not step:
                assert scores==control['arms']['full']['0']['scores']
            with torch.no_grad(): rms=logits(m,probe).double().square().mean().sqrt().item(); now=head.double()
            trace[str(step)]=dict(scores=scores,gain_rms=m.norm.detach().double().square().mean().sqrt().item(),radius=now.norm().item(),step_abs=abs_move,step_rel=motion,relative_from_init=(now-w0).norm().item()/radius,max_radius_drift=drift,max_formula_rel_step_error=error,max_mu_rel_error=mu_err,max_nu_rel_error=nu_err,rest_clip_count=rest_clip_count,head_clip_count=clipped,min_head_clip=clip_min,probe_logit_rms=rms)
            row=trace[str(step)]
            assert all(math.isfinite(v) for k,v in row.items() if k!='scores')
            assert all(math.isfinite(v) and v>0 for panel in scores.values() for vals in panel.values() for v in vals)
            if not step:
                assert radius==control['arms']['full']['0']['radius'] and rms==control['arms']['full']['0']['probe_logit_rms'] and row['gain_rms']==1.
            # Persist anonymous scores, never optimizer state or parameters. Link only after fsync.
            snap = out.with_suffix(f'.age{step}.json'); temp = snap.with_suffix('.tmp')
            with temp.open('x') as f:
                json.dump(dict(seed=seed,runner=runner_hash(),age=step,row=row,counts=counts,schedule=r['schedule']),f,allow_nan=False)
                f.flush(); os.fsync(f.fileno())
            os.link(temp,snap); temp.unlink()
            print(seed,arm,step,'checked',flush=True)
    r.update(dev_events=0,seconds=time.monotonic()-t0)
    with out.open('x') as f: json.dump(r,f,allow_nan=False,indent=2); f.write('\n')

# END RUNNER
if __name__=="__main__": run()
