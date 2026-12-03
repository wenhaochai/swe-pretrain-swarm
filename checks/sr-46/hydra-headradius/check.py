"""Local anonymous aggregate checker; optional matched scratch reproduction mode."""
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
    for arm in ('full','half'):
        m=build(False,seed); m.use_hydramem=True; head=m.lm_head.weight; proj=m.memory.ngram_proj.weight
        assert head.requires_grad and head.dtype==torch.float32 and head.shape==(2048,32) and head.data_ptr()!=m.embed.weight.data_ptr() and torch.equal(head,(m.embed.weight*32)/math.sqrt(32))
        with torch.no_grad():
            if arm=='full': initial={k:p.clone() for k,p in m.named_parameters()}; m.eval(); init_logits=logits(m,probe)
            else:
                head.mul_(.5); m.eval(); assert torch.equal(logits(m,probe),.5*init_logits)
                for k,p in m.named_parameters(): assert torch.equal(p,initial[k]*.5 if p is head else initial[k])
        rest=[p for p in m.parameters() if p is not head]; opt=torch.optim.AdamW([dict(params=[p for p in rest if p is not proj]),dict(params=[proj],lr=.002*.5/math.sqrt(160))],lr=.002,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
        assert not opt.state and len(rest)+1==len(list(m.parameters()))
        mu=torch.zeros_like(head); nu=torch.zeros_like(head); scalar=torch.tensor; lr=scalar(LR); w0=head.detach().double().clone(); radius=w0.norm().item()
        drift=motion=abs_move=error=mu_err=nu_err=0.; clipped=0; clip_min=1.; trace={}; r['arms'][arm]=trace
        for step in range(257):
            if step:
                m.train(); m.zero_grad(set_to_none=True); batch=sched[step-1]; weights=weight[batch]; loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); obj=(weights*loss).sum()/weights.sum(); assert torch.isfinite(obj); obj.backward()
                with torch.no_grad():
                    g=head.grad; gn=g.float().square().sum().sqrt(); clip=(mgn/gn.clamp(min=1e-12)).clamp(max=1); assert torch.isfinite(gn); clipped+=int(clip<1); clip_min=min(clip_min,float(clip)); before=head.double(); bc1=1-b1**step; bc2=1-b2**step
                    # Independent direct one-step oracle from pre-step state, in double precision.
                    gd=g.double()*min(1.,mgn/max(g.double().norm().item(),1e-12)); md=b1*mu.double()+(1-b1)*gd; vd=b2*nu.double()+(1-b2)*gd.square(); ud=(md/bc1)/((vd/bc2).sqrt()+eps); candidate=before-LR*before.norm()*ud/ud.norm(); expected=candidate*(before.norm()/candidate.norm())
                    u,sc=prod._adamh_sharded_part1(head,g,mu,nu,clip,b1,scalar(1-b2),scalar(bc1),scalar(bc2),eps)
                    act=prod._adamh_sharded_part2(head,u,sc,lr,torch.float32); assert torch.equal(act,head)
                    now=head.double(); abs_move=(now-before).norm().item(); motion=abs_move/before.norm().item(); drift=max(drift,abs(now.norm().item()/radius-1)); error=max(error,(now-expected).norm().item()/abs_move); mu_err=max(mu_err,(mu.double()-md).norm().item()/md.norm().item()); nu_err=max(nu_err,(nu.double()-vd).norm().item()/vd.norm().item()); assert drift<1e-5 and error<2e-5 and mu_err<1e-5 and nu_err<1e-5
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(rest,1.)); opt.step()
            if step in AGES:
                causal(m); scores={k:evaluate(docs) for k,docs in panels.items()}; assert not s._DEV_EVENTS
                if not step:
                    for p,bb in scores.items():
                        for k,vals in bb.items():
                            if arm=='full': assert sum(vals)==old['runs']['0']['aligned'][p][k]
                            else: assert vals==hh['runs']['0'][p][k]
                with torch.no_grad(): rms=logits(m,probe).double().square().mean().sqrt().item(); now=head.double()
                trace[str(step)]=dict(scores=scores,radius=now.norm().item(),step_abs=abs_move,step_rel=motion,relative_from_init=(now-w0).norm().item()/radius,max_radius_drift=drift,max_formula_rel_step_error=error,max_mu_rel_error=mu_err,max_nu_rel_error=nu_err,head_clip_count=clipped,min_head_clip=clip_min,probe_logit_rms=rms)
                print(seed,arm,step,'checked',flush=True)
    r.update(dev_events=0,seconds=time.monotonic()-t0)
    with out.open('x') as f: json.dump(r,f,allow_nan=False,indent=2); f.write('\n')

# END RUNNER
if len(sys.argv)==3: run()

SCHED = ('d9793c51b7306d728ac485bd272766ccec5c9d5c77f3846ca77baefbba65e214','2729ab1d12c61647859bf5166a6e786a71aea419e0fb4fa2562ad39b22186237')

def load(path,digest):
    assert hfile(path)==digest,path
    return json.loads(path.read_bytes())

def verify(results):
    assert hfile(PROD)==PDIG
    panels={'transfer':(32,7962,3002,29702),'original':(14,3924,1562,12746)}
    seeds=list(HDIG); runs={}; archive_delta={}
    print('head: seed arm step | Frobenius norm | absolute step | relative step | relative from init | fixed-probe logit RMS')
    for i,seed in enumerate(seeds):
        h=load(HALF/f'{seed}.json',HDIG[seed]); f=load(REF/f'{seed}-scaled.json',h['archive']); z=load(SHIFT/f'{seed}.json',h['zero_archive']); raw=json.loads((results/f'{seed}.json').read_bytes()); runs[seed]=a=raw['arms']
        assert raw['runner']==runner_hash() and raw['seed']==seed and raw['cpu']==27+i and raw['prod']==PDIG and raw['archive']==h['archive'] and raw['half']==HDIG[seed] and raw['schedule']==SCHED[i]
        assert raw['counts']==h['counts'] and raw['dev_events']==0 and raw['seconds']>0 and set(a)=={'full','half'}
        assert a['half']['0']['radius']==.5*a['full']['0']['radius'] and a['half']['0']['probe_logit_rms']==.5*a['full']['0']['probe_logit_rms']
        for arm,ages in a.items():
            assert list(ages)==list(map(str,AGES)); init=ages['0']['radius']
            for t,row in ages.items():
                assert 0<=row['max_radius_drift']<1e-5 and abs(row['radius']/init-1)<=row['max_radius_drift']+1e-14
                assert 0<=row['max_formula_rel_step_error']<2e-5 and all(0<=row[k]<1e-5 for k in ('max_mu_rel_error','max_nu_rel_error'))
                assert 0<=row['head_clip_count']<=int(t) and 0<row['min_head_clip']<=1
                assert 0<=row['step_rel']<=LR*1.001 and row['step_abs']>=0 and row['probe_logit_rms']>0 and 0<=row['relative_from_init']<=2.0001
                if t=='0': assert row['step_rel']==row['relative_from_init']==0
                else: assert row['step_abs']>0 and math.isclose(row['step_abs']/init,row['step_rel'],rel_tol=1e-5)
                print(f"{seed} {arm:4} {t:>3} | {row['radius']:.7f} | {row['step_abs']:.7f} | {row['step_rel']:.7f} | {row['relative_from_init']:.7f} | {row['probe_logit_rms']:.5f}")
                for p,(n,nb,na,no) in panels.items():
                    assert len(raw['counts'][p])==n and list(map(sum,zip(*raw['counts'][p])))==[nb,na,no]
                    for k in ('arg_bits','other_bits'):
                        v=row['scores'][p][k]; assert len(v)==n and all(math.isfinite(x) and x>0 for x in v)
                        if t=='0':
                            if arm=='half': assert v==h['runs'][t][p][k]
                            else: assert sum(v)==z['runs'][t]['aligned'][p][k]
                        oldfull=sum(f['runs'][t][p][k]) if t!='0' else z['runs'][t]['aligned'][p][k]
                        archive_delta[seed,t,p,k]=sum(h['runs'][t][p][k])-oldfull
    print('Negative delta favors half. W/T/L pairs strict unrounded repo bits; pooled pairs summed across seeds first.')
    print('panel step seeds bucket | full half delta | W/T/L | archived AdamW delta | new minus archived delta')
    for p,(n,nb,na,no) in panels.items():
        for t in map(str,AGES):
            for ss in ([seeds[0]],[seeds[1]],seeds):
                for k,d in [('arg_bits',nb),('other_bits',no)]:
                    arms=[[runs[s][arm][t]['scores'][p][k] for s in ss] for arm in ('full','half')]; denom=len(ss)*d
                    full,half=[sum(map(sum,arm))/denom for arm in arms]; df=half-full
                    dif=[sum(h[j]-f[j] for f,h in zip(*arms,strict=True)) for j in range(n)]
                    wtl='/'.join(str(sum(test(v) for v in dif)) for test in (lambda v:v<0,lambda v:v==0,lambda v:v>0))
                    old=sum(archive_delta[s,t,p,k] for s in ss)/denom
                    print(f"{p:8} {t:>3} {ss[0] if len(ss)==1 else 'pool ':5} {k:10} | {full:.7f} {half:.7f} {df:+.7f} | {wtl:8} | {old:+.7f} | {df-old:+.7f}")

if len(sys.argv)<=2: verify(Path(sys.argv[1]) if len(sys.argv)==2 else HOME)
