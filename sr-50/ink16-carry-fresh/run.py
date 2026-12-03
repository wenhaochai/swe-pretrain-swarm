"""python3 -I run.py {fit,score,report} LOCAL_RUNTIME -- run serially, in this order.
Only score reads the new panels; only fit updates weights. Re-entry skips verified endpoints.
"""
import os,sys,fcntl,hashlib,json,math,subprocess,inspect,statistics
from pathlib import Path
from collections import OrderedDict
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_CPU_BF16_TEST='1',TOKENIZERS_PARALLELISM='false')
sys.dont_write_bytecode=True
lock=open('/tmp/sr50-prefix-loss-control.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];U=Path(sys.argv[2]).resolve(); assert ROOT not in U.parents and U!=ROOT
sys.path.insert(0,str(HERE.parent/'ink16-noreset-transfer'));import screen as S
f=S.f; SRC=S.SRC; sys.path.insert(0,str(SRC));import inkling_trunk as T, model,optim_zero1 as O
assert not f.git('diff',f.ARMS['fourier'][1],'--',SRC) and not f.git('diff','HEAD','--',HERE/'run.py',HERE/'split.json',HERE/'prereg.json')
assert all(Path(m.__file__).resolve().parent==SRC for m in (model,T,O))
reset=T._ckpt_post; code=inspect.getsource(reset);assert code.count(S.OLD)==1
patch=(HERE.parent/'ink16-noreset-transfer/boundary.patch').read_text().splitlines(keepends=True)[3:];before=''.join(l[1:] for l in patch if l[0] in ' -');after=''.join(l[1:] for l in patch if l[0] in ' +');assert code.count(before)==1 and code.replace(before,after)==code.replace(S.OLD,S.NEW)
ns={};exec(compile(code.replace(before,after),'boundary.patch','exec'),T.__dict__,ns);carry=ns['_ckpt_post'];seeds=[51971,51973];arms=['reset','carry'];cu=torch.tensor([0,192],dtype=torch.int32)
H=f.H; dump=f.out; read=lambda p:json.loads(p.read_text()); srcsha=H(Path(__file__).read_bytes()); split=read(HERE/'split.json');assert split['cache_sha']==f.INPUT
c=dict(T.INKLING_CONFIG,vocab=1024,bos_id=1012,eos_id=1013,seq_len=192,hidden=32,inter=96,heads=2,kv_heads=1,head_dim=16,layers=16,loop_start=4,loop_end=12,loop_num_passes=1,sliding_window_every_n=4,n_layers_per_attn_res_block=4,fourier_near=64,fourier_freqs=32)
with np.load(U/'windows.npz',allow_pickle=False) as z:c['vocab'],c['bos_id'],c['eos_id']=map(int,z['v'])
cfgsha=H(json.dumps(c,sort_keys=True).encode());assert cfgsha==read(HERE.parent/'ink16-fourier-matched/fourier-41501.json')['cfg_sha']

def digest(items):
    h=hashlib.sha256()
    for k,t in items:
        a=t.detach().contiguous().reshape(-1).view(torch.uint8);h.update(str((k,list(t.shape),str(t.dtype))).encode()+a.numpy().tobytes())
    return h.hexdigest()

def model_for(s,arm):
    torch.manual_seed(s);T._ckpt_post={'reset':reset,'carry':carry}[arm];m=model.Inkling2Mini(c);m.reset_parameters(s)
    assert len(m.layers)==16 and m.message_queries is None and [b.layer_idx for b in m.layers if b.is_block_boundary]==[0,4,8,12] and [b.layer_idx for b in m.layers if not b.is_sliding]==[3,7,11,15];return m

def ck(s,a,step):return U/f'{s}-{a}-raw{step}.pt'
def receipt(s,a):return HERE/f'fit-{s}-{a}.json'

def raw_state(m,o):
    # Read masters into a separate state_dict. Never synchronize/mutate the training model at 32.
    st=OrderedDict((k,v.detach().clone()) for k,v in m.state_dict().items());names={id(p):n for n,p in m.named_parameters()}
    for key,ids in o.groups.items():
        for slot,idx in enumerate(ids):
            mat=o.P_sh[key][slot];st[names[id(o.muon_params[idx])]].copy_(mat.T if o.is_transposed[idx] else mat)
    st[names[id(o.head)]].copy_(o.head_sh[:o.head_vocab]);return st

def check_receipt(s,a):
    r=read(receipt(s,a));assert (r['seed'],r['arm'],r['source_sha'],r['cfg_sha'],r['cache_sha'],r['updates'])==(s,a,srcsha,cfgsha,f.INPUT,96)
    for step in (32,96):assert H(ck(s,a,step).read_bytes())==r['checkpoint_sha'][str(step)]
    return r

def fit():
    cache=U/'windows.npz';assert H(cache.read_bytes())==f.INPUT
    with np.load(cache,allow_pickle=False) as z:
        x=z['train'];masks=z['trainmask'];assert masks.shape==(640,384) and not masks[:,:193].any();x=np.c_[x[:,:1],x[:,-191:]];masks=np.c_[masks[:,:1],masks[:,-191:]]
    for s in seeds:
        for a in arms:
            if len(sys.argv)>3 and sys.argv[3:]!=[str(s),a]:continue
            if receipt(s,a).exists():check_receipt(s,a);continue
            m=model_for(s,a);init=digest(m.state_dict().items());m.train();o=O.ShardedSplitMuonH(m,rank=0,world=1,mom_warm_steps=4,head_row_eq=.15,wd_emb=.04)
            assert len(o.adam.state)==o.t==0 and o.cum_b1==o.cum_b2_head==o.cum_b2_muon==1
            vals=list(m.state_dict().items())+[(k,getattr(o,k)) for k in ('head_sh','head_act_pad','h_mu_sh','h_nu_sh','adam_flat_buf')];vals +=[(str((k,i)),v) for k in ('P_sh','buf_sh','v_bufs','w_act_tot') for i,v in sorted(getattr(o,k).items())];opt_init=digest(vals)
            idx=np.random.RandomState(s).randint(0,640,96);stream=H(idx.astype('<i8').tobytes()+x[idx].astype('<i8').tobytes()+masks[idx].tobytes());rng=H(torch.get_rng_state().numpy().tobytes());weights={};logs=[]
            if a=='carry':
                ref=check_receipt(s,'reset');assert (init,opt_init,stream,rng)==tuple(ref[k] for k in ('init_sha','optimizer_init_sha','stream_sha','rng_sha'))
            for step,i in enumerate(idx,1):
                xx=torch.from_numpy(x[i]);mask=torch.from_numpy(masks[i,1:]);w=torch.where(mask,1.,.28);o.zero_grads();h=m.hidden(xx,cu,192);head=o.head_act_pad.detach().float().requires_grad_();ce=F.cross_entropy(F.linear(h[:-1].float(),head),xx[1:],reduction='none');loss=(ce*w).sum()/w.sum();assert loss.isfinite();loss.backward()
                cd=max(0.,(step-72)/24);mult=min(step/4,1.)*(1-.985*cd);o.step(.024*mult,.008*mult,head.grad,[],mom_cd_frac=cd);assert o.t==step
                if step in (1,32,72,96):logs.append([step,float(loss.detach())]);print(s,a,step,flush=True)
                if step in (32,96):
                    st=raw_state(m,o)
                    if step==96:
                        o.sync_fp32_to_model(mode='raw');assert all(torch.equal(m.state_dict()[k],v) for k,v in st.items())
                    p=ck(s,a,step);torch.save(st,p.with_suffix('.tmp'));os.replace(p.with_suffix('.tmp'),p);weights[step]=H(p.read_bytes())
            dump(receipt(s,a),dict(seed=s,arm=a,updates=o.t,train_rows=idx.tolist(),train_arg_tokens=int(masks[idx].sum()),stream_sha=stream,init_sha=init,optimizer_init_sha=opt_init,rng_sha=rng,cfg_sha=cfgsha,params=m.param_counts()['total_params'],optimizer_source_sha=H((SRC/'optim_zero1.py').read_bytes()),cache_sha=f.INPUT,source_sha=srcsha,checkpoint_sha=weights,training_loss=logs,torch_version=str(torch.__version__)))

def score():
    for s in seeds:
        for a in arms:check_receipt(s,a)
    assert H((U/'held.npz').read_bytes())==split['held_sha']
    with np.load(U/'held.npz',allow_pickle=False) as z, torch.no_grad():
        for s in seeds:
            for a in arms:
                m=model_for(s,a);m.eval();out=[]
                for step in (32,96):
                    m.load_state_dict(torch.load(ck(s,a,step),map_location='cpu',weights_only=True));m._ws_dirty=True
                    for tag in 'CD':
                        bits=[];by=[];nt=[];prov=[r for r in split['rows'] if r['panel']==tag];assert len(prov)==24
                        for row,mask,b,r in zip(z[tag],z[tag+'mask'],z[tag+'bytes'],prov,strict=True):
                            assert H(row.astype('<i8').tobytes()+mask.tobytes())==r['window_sha'] and b==r['arg_bytes'] and int(mask.sum())==r['arg_tokens'];xx=torch.from_numpy(row);pos=torch.from_numpy(np.flatnonzero(mask));h=m.hidden(xx,cu,192);v=F.cross_entropy(m.lm_head(h[pos-1].float()),xx[pos],reduction='none').double().sum().item()/math.log(2);assert math.isfinite(v) and v>0;bits.append(v);by.append(int(b));nt.append(len(pos))
                        out.append(dict(step=step,panel=tag,arg_bits=sum(bits),arg_bytes=sum(by),arg_tokens=sum(nt),bits_per_byte=sum(bits)/sum(by),window_bits=bits))
                dump(HERE/f'score-{s}-{a}.json',dict(seed=s,arm=a,source_sha=srcsha,held_sha=split['held_sha'],checkpoint_sha=check_receipt(s,a)['checkpoint_sha'],cells=out))

def report():
    rows=[];summary={}
    for step in (32,96):
        for s in seeds:
            for tag in 'CD':
                v=[]
                for a in arms:
                    obj=read(HERE/f'score-{s}-{a}.json');assert obj['source_sha']==srcsha and obj['held_sha']==split['held_sha'] and obj['checkpoint_sha']==check_receipt(s,a)['checkpoint_sha'];v.append(next(c for c in obj['cells'] if c['step']==step and c['panel']==tag))
                r,c=v;b=r['arg_bytes'];assert b==c['arg_bytes']==sum(p['arg_bytes'] for p in split['rows'] if p['panel']==tag)
                rows.append(dict(step=step,seed=s,panel=tag,arg_bytes=b,arg_tokens=r['arg_tokens'],reset_bits=r['arg_bits'],carry_bits=c['arg_bits'],reset_bpb=r['bits_per_byte'],carry_bpb=c['bits_per_byte'],delta=(c['arg_bits']-r['arg_bits'])/b))
        d=[r['delta'] for r in rows if r['step']==step];summary[step]=dict(equal_cell_mean=statistics.mean(d),negative=sum(x<0 for x in d))
    dump(HERE/'results.json',dict(cells=rows,summary=summary,primary_gate=summary[96]['negative']==4))

if __name__=='__main__':{'fit':fit,'score':score,'report':report}[sys.argv[1]]()
