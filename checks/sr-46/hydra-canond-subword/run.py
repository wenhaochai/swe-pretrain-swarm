"""Canon-D on or off at 4096 rows and fixed width on Stage-5's train-only S2 subword panel.
Run: python3 -I -B run.py NEW_JSON. No checkpoint or fitted tokenizer is saved.
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

D = Path('/workspace')
out = Path(sys.argv[1]); assert not out.exists() and sys.flags.isolated
os.environ.update(INKLING_STAGE5_BASE=str(D/'inkling2-quiet-msggate-eq3349'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
cpus = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0, {cpus[-1]})
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
f = D/'ablate_stage5_hydra46.py'; assert sha(f)=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
spec = importlib.util.spec_from_file_location('stage',f); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
np,torch,F = s.np,s.torch,s.F; torch.set_num_threads(1); torch.set_num_interop_threads(1)
t0=time.monotonic(); T,B=160,2
V,bos,eos,ids,w,val=s.load_train_panel_eos('s2',220,240,14,202604)
assert (len(ids)-1)%T==0 and sum(z[2] for z in val.values())==3924
# Each pack begins with the previous separator and ends with the final lexical ID;
# score its 159 lexical targets plus the separator according to the Stage-5 weights.
x=torch.from_numpy(ids[:-1].reshape(-1,T)); y=torch.from_numpy(ids[1:].reshape(-1,T)); weight=torch.from_numpy(w[1:].reshape(-1,T))
assert (x[:,0]==eos).all() and (weight[:,0]==0).all() and (weight[:,-1]==0).all()
cfg=dict(vocab=V,bos_id=bos,eos_id=eos,hidden=32,inter=96,layers=6,heads=4,kv_heads=2,head_dim=8,sliding_window_size=32,d_rel=4,rel_extent=32,qk_l2_clip_threshold=5.656854,rel_l2_clip_threshold=4.,n_layers_per_attn_res_block=3,full_attn_every_n=6,loop_start=3,loop_end=6,loop_num_passes=1,loop_gate_rank=8,checkpoint_loop=False,split_checkpoint_loop=False)
def build(canon,seed):
    m=s.HydraStage5Inkling(cfg,'H2a_hydramem_source'); m.memory=s.EosHydraNgramMemory(V,32,rows=4096,ngram_dim=80)
    if canon:
        m.use_canon_d=True
        for blk in m.layers:
            for name in ('canon_d_gate','canon_d_up'):
                blk.register_parameter(name,torch.nn.Parameter(torch.zeros(4,1,cfg['inter'])))
    m.init_weights(seed);return m

def logits(m,seq):
    cu,_=s.MB.doc_boundaries(seq,eos_id=eos); return F.linear(m.hidden(seq.flatten(),cu),m.lm_head.weight).reshape(*seq.shape,V)

ordered=[val[k] for k in sorted(val)]
r=dict(source_sha256=sha(Path(__file__)),stage_sha256=sha(f),vocab=V,seeds=[46211,46212],steps=32,batch=B,train_context=T,fit_windows=len(x),per_repo_bytes=[z[2] for z in ordered],per_repo_targets=[int(z[1][1:].sum()) for z in ordered],runs={})
def save():
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');tmp.replace(out)
base=D/'hydra-bperows46';assert sha(base/'run.py')=='1dea4d0e4f64651548b303393e4d949012a494ad4c3abdbcb7abf4bafee9001a'
assert sha(base/'paired.json')=='9ea72b5e32c230b95fe2a025acf1ef39ac71214778af507b884b144a27588742'
ref=json.loads((base/'paired.json').read_bytes());r['reference_sha256']=sha(base/'paired.json')
for key in ('stage_sha256','per_repo_bytes','per_repo_targets','fit_windows','seeds','vocab'):assert r[key]==ref[key]
save()
for seed in r['seeds']:
    sched=np.random.default_rng(seed).integers(0,len(x),size=(r['steps'],B)); models=[build(canon,seed) for canon in (False,True)]
    a,b=map(lambda m:dict(m.named_parameters()),models);assert all(torch.equal(v,b[k]) for k,v in a.items()); extra=set(b)-set(a);assert len(extra)==12 and all('canon_d_' in k and b[k].count_nonzero()==0 for k in extra)
    with torch.no_grad(): assert torch.equal(logits(models[0],x[:2]),logits(models[1],x[:2]))
    cells=r['runs'][str(seed)]={}
    for arm,m in zip(('hash','hash_canon'),models):
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False)
        for batch in sched:
            loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch];opt.zero_grad();((weights*loss).sum()/weights.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        assert m.memory.ngram_proj.weight.count_nonzero()>0;m.eval();bits=[]
        with torch.no_grad():
            orig=x[:2].clone();saved=logits(m,orig);orig[:,80:]=bos;assert torch.equal(saved[:,:80],logits(m,orig)[:,:80])
            for seq,mask,nb in ordered:
                seq=torch.from_numpy(seq)[None]; nll=F.cross_entropy(logits(m,seq[:,:-1]).transpose(1,2),seq[:,1:],reduction='none');bits.append(float(nll[0,torch.from_numpy(mask[1:])].double().sum()/math.log(2)))
        cells[arm]=dict(per_repo_bits=bits,bpb=sum(bits)/sum(r['per_repo_bytes']))
        if arm=='hash':assert bits==ref['runs'][str(seed)]['4096']['per_repo_bits']
        else:
            norms={k:float(b[k].detach()[1:].norm()) for k in sorted(extra)};assert all(v>0 and math.isfinite(v) for v in norms.values());cells[arm]['lag123_norms']=norms
        save();print(seed,arm,cells[arm]['bpb'],flush=True)
    d=[a-b for a,b in zip(cells['hash_canon']['per_repo_bits'],cells['hash']['per_repo_bits'])];cells.update(delta=sum(d)/sum(r['per_repo_bytes']),wins=sum(v<0 for v in d));save()
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
