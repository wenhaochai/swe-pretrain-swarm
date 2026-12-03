"""Transfer matched-window residual/predictor marginal contrasts to the H2a subword trunk."""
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
cpus = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0, {29 if 29 in cpus else cpus[0]})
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
# Pick 128 fit windows before training, independently of optimizer schedules, checkpoint and labels.
cal=np.sort(np.random.default_rng(9327).choice(len(x),size=128,replace=False));ca=weight[cal]==1;cv=weight[cal]>0;cy=y[cal]; assert (ca<=cv).all() and int(cv.sum())>int(ca.sum())>0
obs=torch.bincount(cy[ca],minlength=V).double();bg=torch.bincount(cy[cv],minlength=V).double();logp=lambda v:((v+1)/(v.sum()+V)).log(); prior=(.5*(logp(obs)-logp(bg))).float()
r.update(cal_windows=len(cal),cal_arg=int(ca.sum()),cal_lex=int(cv.sum()),cal_sha256=hashlib.sha256(cal.astype('<i8').tobytes()).hexdigest());save()
for seed in r['seeds']:
    sched=np.random.default_rng(seed).integers(0,len(x),size=(r['steps'],B));m=build(False,seed);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False)
    for batch in sched:
        loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none');weights=weight[batch];opt.zero_grad();((weights*loss).sum()/weights.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    m.eval(); cell={};r['runs'][str(seed)]=cell
    with torch.inference_mode():
        e=torch.zeros(V,dtype=torch.float64)
        for ii in torch.from_numpy(cal).split(2):
            zz=logits(m,x[ii]);e+=zz[weight[ii]==1].double().softmax(-1).sum(0)
        assert abs(float(e.sum()-obs.sum()))<1e-8; residual=(.5*((obs+1)/(e+1)).log()).float()
        for name,bias in [('raw',0.),('matched_prior',prior),('residual',residual)]:
            argbits=[];outbits=[];outside_n=[]
            for seq,mask,nb in ordered:
                xi=torch.from_numpy(seq)[None];target=xi[:,1:];mask=torch.from_numpy(mask[1:]);outside=(~mask)&(target[0]!=eos)
                raw=logits(m,xi[:,:-1]);z=raw+bias;bits=F.cross_entropy(z.transpose(1,2),target,reduction='none')[0].double()/math.log(2)
                argbits.append(float(bits[mask].sum()));outbits.append(float(bits[outside].sum()));outside_n.append(int(outside.sum()))
            cell[name]=dict(arg_bits=argbits,other_bits=outbits);assert sum(outside_n)==12746
            if name=='raw':assert max(abs(a-b) for a,b in zip(argbits,ref['runs'][str(seed)]['4096']['per_repo_bits']))<1e-9
        cell['expected_total']=float(e.sum());r['other_tokens']=outside_n;save();print(seed,[(k,sum(cell[k]['arg_bits'])/3924,sum(cell[k]['other_bits'])/12746) for k in ('raw','matched_prior','residual')],flush=True)
assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
