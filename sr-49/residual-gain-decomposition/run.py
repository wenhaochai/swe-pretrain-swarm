"""Fixed versus learnable post-convolution gains. CPU, /data/train only, no weights or examples saved."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'crop-local-copy-audit'))
from run import previous_starts, train

T, STEPS = 128, 64
SEEDS = (101,202,303)


def gains(model, arm, start=(2.,.5)):
    """Apply gains AFTER each post-convolution and before adding the residual."""
    attn, mlp = {}, {}
    for blk in model.layers:
        for table, name, weight, val in [(attn,'a_gain',blk.post_attn_sconv,start[0]),(mlp,'m_gain',blk.post_mlp_sconv,start[1])]:
            v = torch.full((model.c['hidden'],),val)
            if arm == 'learned': blk.register_parameter(name,torch.nn.Parameter(v))
            else: blk.register_buffer(name,v)
            table[id(weight)] = getattr(blk,name)
    def wrapper(fn, table, idx):
        def apply(*args): return fn(*args) * table[id(args[idx])]
        return apply
    return wrapper(ORIG_A,attn,4), wrapper(ORIG_M,mlp,5)


ORIG_A, ORIG_M = train.M._ATTN_POST, train.M._MLP_POST
import importlib.util
spec=importlib.util.spec_from_file_location('paired_fixture',HERE.parent/'crop-local-copy-paired/run.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
windows=fixture.windows


def prepare_trials(select_docs=None, tail_from=None):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    src,offs=train.load_source_tokens('/data/train'); dec=train.SourceDecoder('/data/tokenizer/tokenizer.json')
    docs=np.random.default_rng(4912).choice(len(offs),96,replace=False) if select_docs is None else select_docs(len(offs))
    fit,held=docs[:72],docs[72:]; assert len(set(docs))==96 and not set(fit)&set(held)
    tok=train.fit_copy_tokenizer(src,offs[fit],dec,target_vocab=2048,fit_docs=72,seed=0,slice_toks=1024,system_macro=True);tag=train.ToolArgsTokenTagger(tok)
    data=windows(tok,tag,src,offs,dec,fit,8);panel=windows(tok,tag,src,offs,dec,held,4)
    def batch(rows):return [torch.from_numpy(np.stack(x)) for x in zip(*(r[:5] for r in rows))]
    def logits(model,x):
        cu,mx=train.M.doc_boundaries(x,eos_id=tok.eos_id); h=model.hidden(x.flatten(),cu,mx)
        return F.linear(h,model.lm_head.weight.to(h.dtype)).float().view(len(x),T,-1)[:,:-1]
    cfg=dict(vocab=tok.vocab_size,hidden=64,inter=192,layers=6,heads=4,kv_heads=2,head_dim=16,seq_len=T,sliding_window_size=32,d_rel=8,rel_extent=32,loop_start=3,loop_end=3,loop_num_passes=1,n_layers_per_attn_res_block=3,checkpoint_loop=False,xsa_mode='none',depth_heads=1,unit_sconv=False)
    def trial(seed,arm,draws,start=(2.,.5)):
        torch.manual_seed(seed); m=train.M.Inkling2Mini(cfg);m.init_weights(seed); touched=0; stream=hashlib.sha256();initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
        train.M._ATTN_POST,train.M._MLP_POST=gains(m,arm,start)
        learn=[p for name,p in m.named_parameters() if name.endswith(('_gain'))]; ids={id(p) for p in learn}
        opt=torch.optim.AdamW([dict(params=[p for p in m.parameters() if id(p) not in ids]),dict(params=learn,weight_decay=0.)],lr=.003,weight_decay=.01)
        for step,idx in enumerate(draws):
            x,c,v,mask,lost=batch([data[i] for i in idx]);stream.update(x.numpy().tobytes());touched+=int(lost.sum());wt=torch.tensor([.12,.04,.28,.20,.28,.36,1.24,.96,.42])[c.long()]*v
            z=logits(m,x);nll=F.cross_entropy(z.reshape(-1,tok.vocab_size),x[:,1:].reshape(-1),reduction='none').reshape_as(c);loss=(wt*nll).sum()/wt.sum();assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.param_groups[0]['lr']=.003*min(1.,(step+1)/5)*(.2+.8*(1+math.cos(math.pi*step/(STEPS-1)))/2);opt.param_groups[1]['lr']=opt.param_groups[0]['lr'];opt.step()
        m.eval();by={};tail_by={}
        if tail_from is not None: assert 1 <= tail_from < T
        with torch.no_grad():
            for j in range(0,len(panel),4):
                rs=panel[j:j+4];x,_,_,mask,_=batch(rs);z=logits(m,x);n=F.cross_entropy(z.reshape(-1,tok.vocab_size),x[:,1:].reshape(-1),reduction='none').reshape_as(mask)
                for row,mk,ce in zip(rs,mask,n):
                    b=by.setdefault(row[-1],[0.,0]);b[0]+=float(ce[mk].double().sum());b[1]+=int(mk.sum())
                    if tail_from is not None:
                        # ce[j] predicts input position j+1 in this crop.
                        selected=ce[tail_from-1:][mk[tail_from-1:]]
                        if selected.numel():
                            b=tail_by.setdefault(row[-1],[0.,0]);b[0]+=float(selected.double().sum());b[1]+=selected.numel()
        drift=max(float((getattr(b,name).detach()-init).abs().max()) for b in m.layers for name,init in [('a_gain',start[0]),('m_gain',start[1])])
        assert (drift>0)==(arm=='learned'); train.M._ATTN_POST,train.M._MLP_POST=ORIG_A,ORIG_M
        assert touched>0
        extra={} if tail_from is None else dict(tail_equal_session_nats=float(np.mean([n/k for n,k in tail_by.values()])),tail_pooled_nats=sum(n for n,k in tail_by.values())/sum(k for n,k in tail_by.values()),tail_targets=sum(k for n,k in tail_by.values()),tail_sessions=len(tail_by))
        return dict(**extra,gain_drift=drift,equal_session_nats=float(np.mean([n/k for n,k in by.values()])),pooled_nats=sum(n for n,k in by.values())/sum(k for n,k in by.values()),targets=sum(k for n,k in by.values()),sessions=len(by),affected_train_exposures=touched,initial=initial,stream=stream.hexdigest())
    print('prepared train/panel windows',len(data),len(panel),flush=True)
    return trial,len(data)


def main():
    trial,n=prepare_trials(); out={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(STEPS)]; pair={}
        pair['unit']=json.loads((HERE.parent/'crop-local-copy-paired/results.json').read_text())[str(seed)]['session']
        for arm in (('fixed','learned') if seed!=202 else ('learned','fixed')):
            pair[arm]=trial(seed,arm,draws); print(seed,arm,pair[arm],flush=True)
        for k in ('initial','stream','targets','sessions','affected_train_exposures'):
            assert pair['unit'][k]==pair['fixed'][k]==pair['learned'][k]
        pair['delta']={v+'-'+u:{k:pair[v][k]-pair[u][k] for k in ('equal_session_nats','pooled_nats')} for v,u in [('fixed','unit'),('learned','unit'),('learned','fixed')]};out[seed]=pair
        (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
