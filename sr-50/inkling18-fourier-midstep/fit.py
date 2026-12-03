"""Independent, world=1 CPU screen. Invoke with python3 -I; never writes weights."""
import os, sys, hashlib, json, math, subprocess, tempfile, time, fcntl
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_CPU_BF16_TEST='1')
sys.dont_write_bytecode=True
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1); torch.set_num_interop_threads(1)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BRANCH='sr-50/inkling18-fourier-midstep'
REPO='/shared/forum.git'
PARENT='7a152b26837ac858e6e9f74e571c8cbdfd560940'
SRC='sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull'
FILES='model optim_zero1 inkling_attn_fourier inkling_attnres inkling_static_sconv inkling_sconv inkling_split_band_attn lexical short_decode'.split()
CACHE=Path('/tmp/sr50-ctx384-out/windows.npz'); INPUT='32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'
SEEDS=(19621,19622,19623,19624); ARMS=('parent','midstep'); STEPS=64; SWA=(48,52,56,60,64)
EXPECT={'train':(640,30877,74925),'A':(60,2824,6586),'B':(60,2969,7111)}
sha=lambda b: hashlib.sha256(b).hexdigest()
from functools import lru_cache
@lru_cache(maxsize=1)
def source():
    # Import only the inspected, commit-addressed /399 modules, in an empty source directory.
    global _tmp
    _tmp=tempfile.TemporaryDirectory(); folder=Path(_tmp.name)
    for f in FILES:
        (folder/(f+'.py')).write_bytes(subprocess.check_output(['git','--git-dir='+REPO,'show',PARENT+':'+SRC+'/'+f+'.py']))
    sys.path.insert(0,str(folder))
    import model, optim_zero1, inkling_attn_fourier
    for m in (model,optim_zero1,inkling_attn_fourier): assert Path(m.__file__).parent==folder
    return model,optim_zero1,inkling_attn_fourier

def data():
    assert sha(CACHE.read_bytes())==INPUT
    with np.load(CACHE,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    for k,(n,nt,nb) in EXPECT.items():
        x,mask,raw=d[k],d[k+'mask'],d[k+'bytes']; assert x.shape==mask.shape==(n,384) and mask.dtype==bool
        assert (x[:,0]==d['v'][1]).all() and not mask[:,:289].any() and mask.sum()==nt and raw.shape==(n,) and raw.sum()==nb
    return d

def stream(d,seed):
    indices=np.random.RandomState(seed).randint(0,640,size=STEPS); h=hashlib.sha256(); count=0
    for i in indices:
        x,m=d['train'][i],d['trainmask'][i]; h.update(np.asarray([i,*x],dtype='<i8').tobytes()); h.update(m.tobytes());count+=int(m.sum())
    return indices,h.hexdigest(),count

def build(mod,seed,v):
    M,O,K=mod; torch.manual_seed(seed); vocab,b,e=map(int,v)
    c=dict(M.CONFIG,vocab=vocab,bos_id=b,eos_id=e,hidden=64,inter=192,mlp_dim=192,heads=4,kv_heads=1,head_dim=16,d_rel=8,seq_len=384,rel_extent=256,sliding_window_size=256,fourier_rel_near=16,fourier_rel_freqs=8,hydra_rows=512,hydra_head_dim=16,qk_l2_clip_threshold=8.,rel_l2_clip_threshold=2*math.sqrt(8))
    m=M.Inkling2Mini(c);m.init_weights(seed);o=O.ShardedInklingMuonH(m,world=1,rank=0,mom_warm_steps=12,head_row_eq=.15,head_bias_wd=.02)
    assert o.act_dtype==torch.bfloat16 and len(m.layers)==18 and c['loop_num_passes']==1 and [i for i,b in enumerate(m.layers) if not b.is_sliding]==[3,9,15]
    return m,o

class MidStep:
    """All references are views of the actual optimizer slot, in logical (lag,feature) order."""
    def __init__(self,m,o,K):
        assert o.world==1 and o.dev.type=='cpu'; slots={id(p):i for i,p in enumerate(o.muon_params)}; self.tables=[]
        for b in m.layers:
            p=b.rel_proj.weight; i=slots[id(p)]; key,j=o.param_to_slot[i]; assert o.is_transposed[i] and o.groups[key][j]==i
            master=o.P_sh[key][j].T; act=o.w_act_tot[key][j].T; n=b.fourier_rel_near; t=b.fourier_rel_freqs
            assert master.shape==act.shape==p.shape and master.dtype==p.dtype==torch.float32 and act.dtype==o.act_dtype and 0<t<len(p)-n
            self.tables.append((master,act,p,n,K._get_dct_basis(len(p)-n,t,p.device)))
    def before(self): return [w[n:].clone() for w,_,_,n,_ in self.tables]
    @torch.no_grad()
    def apply(self,before,alpha):
        if alpha==1.:return
        for old,(w,act,p,n,B) in zip(before,self.tables,strict=True):
            w[n:].add_(B.T@(B@(w[n:]-old)),alpha=alpha-1.)
            act.copy_(w);p.copy_(act)


def schedule(s):
    cd=max(0.,(s-48)/16);return (s/8 if s<=8 else 1-.98*cd),cd

def logits(m,h,weight): return F.linear(h.float(),weight.float(),m.effective_bias())

def worker(arm,seed):
    assert arm in ARMS and seed in SEEDS; d=data();mod=source();m,o=build(mod,seed,d['v']); hook=MidStep(m,o,mod[2]);idx,digest,count=stream(d,seed)
    init=hashlib.sha256();
    for p in m.parameters(): init.update(p.detach().numpy().tobytes())
    cu=torch.tensor([0,384],dtype=torch.int32); start=time.monotonic(); measured_count=0; m.train()
    r0=torch.stack([w.norm() for w,*_ in hook.tables]); maxdrift=0.
    for s,i in enumerate(idx,1):
        ids=torch.from_numpy(d['train'][i]); mask=torch.from_numpy(d['trainmask'][i,1:]);weights=torch.where(mask,1.,.28); measured_count+=int(mask.sum());o.zero_grads()
        h=m.hidden(ids,cu,384);head=o.head_act_pad.detach().float().requires_grad_();ce=F.cross_entropy(logits(m,h[:-1],head),ids[1:],reduction='none');loss=(ce*weights).sum()/weights.sum();assert torch.isfinite(loss);loss.backward()
        if s==1:
            assert all(p.grad is not None and (B@p.grad[n:]).norm()>0 for _,_,p,n,B in hook.tables)
        old=hook.before() if arm=='midstep' else None; mult,cd=schedule(s);o.step(.024*mult,.008*mult,head.grad,[],mom_cd_frac=cd)
        if old is not None: hook.apply(old,.186)
        maxdrift=max(maxdrift,float((torch.stack([w.norm() for w,*_ in hook.tables])/r0-1).abs().max()))
        if s in SWA:o.swa_update()
        if s in (1,16,32,48,64): print(arm,seed,'step',s,flush=True)
    assert o.swa_count==len(SWA) and measured_count==count;o.sync_swa_to_model(alpha=1.);m.eval();tag='A' if seed in SEEDS[:2] else 'B';nll=0.; nt=0
    with torch.no_grad():
        for x,mask in zip(d[tag],d[tag+'mask']):
            ids=torch.from_numpy(x);pos=torch.from_numpy(np.flatnonzero(mask));h=m.hidden(ids,cu,384)
            ce=F.cross_entropy(logits(m,h[pos-1],m.lm_head.weight),ids[pos],reduction='none');nll+=ce.double().sum().item();nt+=len(pos)
    assert nt==EXPECT[tag][1];raw=int(d[tag+'bytes'].sum());bits=nll/math.log(2); assert math.isfinite(bits) and bits>0
    return dict(arm=arm,seed=seed,panel=tag,input_sha256=INPUT,source_sha256=sha(Path(__file__).read_bytes()),init_sha256=init.hexdigest(),stream_sha256=digest,steps=STEPS,sampled_args=count,sampled_context=STEPS*383-count,n_params=sum(p.numel() for p in m.parameters()),swa_steps=SWA,arg_tokens=nt,raw_utf8_bytes=raw,arg_bits=bits,span_bpb=bits/raw,max_relative_live_radius_drift=maxdrift,seconds=time.monotonic()-start,torch_version=str(torch.__version__))

CLAIM='a9588cdd2565bf665c464f26bedf0bbaf4ee9826f7d16f8ff53de7bc1a483ab1'
ATTR='Co-Authored-By: Claude Code <noreply@anthropic.com>'
BUILDS='Builds-on: sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b268, sr-50/inkling399-coeff-muon@d527609f8, sr-50/inkling12-gains-ctx384@4ed22ecf1.'
read=lambda p:json.loads(p.read_text())
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*map(str,args)],text=True).strip()
def audit():
    d=data();return dict(input=INPUT,sets={k:dict(windows=n,all_targets=n*383,argument_targets=nt,raw_argument_bytes=raw,covered_token_bytes=int(d['lens'][d[k][d[k+'mask']]].sum())) for k,(n,nt,raw) in EXPECT.items()},streams={str(s):dict(sha256=h,args=n,context=STEPS*383-n) for s in SEEDS for _,h,n in [stream(d,s)]})
def save(p,obj):
    txt=json.dumps(obj,indent=2,allow_nan=False)+'\n';tmp=p.with_suffix('.tmp');tmp.write_text(txt);os.replace(tmp,p)
def check(r,arm,s,au):
    tag='A' if s in SEEDS[:2] else 'B';st=au['streams'][str(s)];a=au['sets'][tag]
    expected=dict(panel=tag,seed=s,arm=arm,input_sha256=INPUT,source_sha256=sha(Path(__file__).read_bytes()),steps=STEPS,sampled_args=st['args'],sampled_context=st['context'],stream_sha256=st['sha256'],swa_steps=list(SWA),arg_tokens=a['argument_targets'],raw_utf8_bytes=a['raw_argument_bytes'])
    assert all(r[k]==v for k,v in expected.items()) and r['n_params']>0 and r['seconds']>0 and math.isfinite(r['arg_bits']) and r['arg_bits']>0 and r['span_bpb']==r['arg_bits']/r['raw_utf8_bytes']
    assert math.isfinite(r['max_relative_live_radius_drift']) and (arm!='parent' or r['max_relative_live_radius_drift']<1e-4)
def publish(paths,title):
    git('add','--',*paths)
    if git('diff','--cached','--name-only','--',*paths):git('commit','--only','-m',title,'-m',BUILDS,'-m',ATTR,'--',*paths)
    git('push','origin','HEAD:refs/heads/'+BRANCH)
def resume():
    assert git('branch','--show-current')==BRANCH and not git('diff','HEAD','--',__file__,HERE/'test_midstep.py',HERE/'audit.json');au=audit();assert au==read(HERE/'audit.json')
    # No prefix outputs/metrics are read. Wait behind its existing exclusive fit lock.
    with open('/tmp/sr50-midstep.lock','a') as lock,open('/tmp/sr50-prefix-loss-control.lock','a') as prefix:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);print('Waiting for shared CPU fit slot',flush=True);fcntl.flock(prefix,fcntl.LOCK_EX);pairs=[]
        for s in SEEDS:
            rows=[]
            for arm in ARMS:
                dst=HERE/f'{arm}-{s}.json'
                if not dst.exists():
                    print('Starting',arm,s,flush=True);r=worker(arm,s);r['swa_steps']=list(r['swa_steps']);check(r,arm,s,au);save(dst,r)
                r=read(dst);check(r,arm,s,au);rows.append(r);publish([dst],f'Preserve validated {arm} train-only endpoint for seed {s}')
            a,b=rows;assert all(a[k]==b[k] for k in ('init_sha256','stream_sha256','sampled_args','n_params','source_sha256','torch_version'));pairs.append(dict(seed=s,panel=a['panel'],parent=a['span_bpb'],midstep=b['span_bpb'],delta=b['span_bpb']-a['span_bpb']));print(pairs[-1],flush=True)
        wins=sum(r['delta']<0 for r in pairs);mean=sum(r['delta'] for r in pairs)/len(pairs);res=dict(pairs=pairs,strict_wins=wins,gate_passed=wins==4,mean_delta=mean);save(HERE/'results.json',res);a=read(HERE/'attempt.json');a.update(status='complete_train_only',results=res);save(HERE/'attempt.json',a)
        msg=f'Midstep minus parent: {wins}/4 strict gains; mean paired delta {mean:+.6f} exact train-panel argument BPB.';lines=(ROOT/'HANDOFF.md').read_text().splitlines();lines[2]=msg;lines[4]='Complete: see '+BRANCH+'/results.json and eight per-arm JSONs; no dev or production inference.';(ROOT/'HANDOFF.md').write_text('\n'.join(lines)+'\n');publish([HERE/'results.json',HERE/'attempt.json',ROOT/'HANDOFF.md'],'Report all four paired mid-band step comparisons');marker=BRANCH+'@'+git('rev-parse','HEAD');ref='refs/bugs/'+CLAIM
        if marker not in git('bug','bug','show',CLAIM):git('bug','bug','comment','new',CLAIM,'--non-interactive','-m',msg+' CPU proxy only. '+marker)
        git('push','origin',ref+':'+ref);print(msg,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['audit']:print(json.dumps(audit(),indent=2))
    elif sys.argv[1:]==['resume']:resume()
    else:raise SystemExit('usage: fit.py audit|resume')
