"""Compare local checkpoints on complete argument spans from excluded TRAIN repositories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/task')
from nanotb.score import load_model, assistant_spans, tool_call_spans, tool_args_spans, model_output_mask

p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('arms',nargs='+',type=Path);p.add_argument('--fresh-middle',action='store_true');p.add_argument('--compare-context', type=int);p.add_argument('--repeat-loss',action='store_true');p.add_argument('--skip-middle-sha256', help='exclude the first 32 eligible middle-call repos after checking their panel digest');interaction=p.add_mutually_exclusive_group()
interaction.add_argument('--head-width-interaction', action='store_true', help='four arms in order: wide aligned, wide independent, narrow aligned, narrow independent')
interaction.add_argument('--group-width-interaction', action='store_true', help='four arms in order: D128 block 3, D128 block 6, D112 block 3, D112 block 6')
interaction.add_argument('--uniform-final-readout', action='store_true', help='two arms: block 3, block 6; compare native versus uniform final depth readout')
interaction.add_argument('--window-lag-interaction', action='store_true', help='four arms: (window,lag)=(32,32),(32,64),(64,32),(64,64)')
a=p.parse_args()
if a.window_lag_interaction:
    configs=[json.loads((arm/'config.json').read_text())['model'] for arm in a.arms]
    assert [(c['sliding_window_size'],c['rel_extent']) for c in configs]==[(32,32),(32,64),(64,32),(64,64)]
if a.uniform_final_readout:
    assert len(a.arms)==2
    configs=[json.loads((arm/'config.json').read_text())['model'] for arm in a.arms]
    assert [(m['hidden'],m['n_layers_per_attn_res_block']) for m in configs]==[(128,3),(128,6)]
    a.arms=a.arms*2
assert not (a.head_width_interaction or a.group_width_interaction) or len(a.arms)==4
if a.group_width_interaction:
    configs=[json.loads((arm/'config.json').read_text())['model'] for arm in a.arms]
    assert [(m['hidden'],m['n_layers_per_attn_res_block']) for m in configs] == [(128,3),(128,6),(112,3),(112,6)]
assert not a.skip_middle_sha256 or a.fresh_middle
assert a.compare_context is None or 64 <= a.compare_context < 256
assert len({hashlib.sha256((d/'custom_tok.json').read_bytes()).digest() for d in a.arms})==1
models=[load_model(str(a.code),str(d),'cpu').eval() for d in a.arms]; n=len(models)
if a.uniform_final_readout:
    with torch.no_grad():
        for native,uniform in zip(models[:2],models[2:]):
            q=native.model.final_input_query
            assert torch.equal(q,uniform.model.final_input_query) and q.count_nonzero()>0
            uniform.model.final_input_query.zero_()
            assert q.count_nonzero()>0 and uniform.model.final_input_query.count_nonzero()==0
with gzip.open(a.fit/'train/sessions.jsonl.gz','rt') as f: excluded={json.loads(line)['repo_key'] for line in f}
# Reserve the original first-short-argument panel: use different repos for the follow-up.
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    old=set()
    for line in f:
        row=json.loads(line);key=row['repo_key'];text=row['text'];
        if not key or key in excluded or key in old: continue
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        if not spans:continue
        u,v=spans[0]
        if not 8<=len(text[u:v].encode())<=200: continue
        off=np.asarray(models[0].token_offsets(text)); idx=np.flatnonzero(model_output_mask(text,off,[(u,v)]));
        if len(idx) and idx[-1]-idx[0]<240 and idx[0]>=1:old.add(key)
        if len(old)==24:break
excluded |= old
def select(text, spans, model):
    sizes=[len(text[u:v].encode()) for u,v in spans]
    if not all(8<=b<=2048 for b in sizes):return None
    offs=np.asarray(model.token_offsets(text))
    targets=[np.flatnonzero(model_output_mask(text,offs,[span])) for span in spans]
    if any(not len(ix) or ix[0]<1 for ix in targets):return None
    return sizes,targets

if a.fresh_middle:
    prior=set()
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line);key=row['repo_key'];text=row['text']
            if not key or key in excluded or key in prior:continue
            spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
            if len(spans)>=2 and select(text,[spans[0],spans[-1]],models[0]) is not None:prior.add(key)
            if len(prior)==32:break
    assert len(prior)==32
    excluded |= prior
skipped=set(); discovery=hashlib.sha256()
panel=hashlib.sha256()
results=[]
short_totals=[]
repeat_rows=[]
with torch.inference_mode(),gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for line in f:
        row=json.loads(line);key=row['repo_key']; text=row['text']
        if not key or key in excluded:continue
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        if len(spans)<(3 if a.fresh_middle else 2):continue
        chosen=[spans[len(spans)//2]] if a.fresh_middle else [spans[0],spans[-1]]
        selected=select(text,chosen,models[0])
        if selected is None:continue
        signature=json.dumps([key,hashlib.sha256(text.encode()).hexdigest(),chosen]).encode()+b'\n'
        if a.skip_middle_sha256 and len(skipped)<32:
            skipped.add(key);excluded.add(key);discovery.update(signature)
            if len(skipped)==32:assert discovery.hexdigest()==a.skip_middle_sha256
            continue
        sizes,targets=selected;ids=models[0].tokenize(text)
        panel.update(signature)
        bits=np.zeros((len(chosen),n))
        short_bits=np.zeros_like(bits)
        if a.repeat_loss:
            parts=np.zeros((*bits.shape,2)); counts=np.zeros((len(chosen),2),dtype=int)
        for j,ix in enumerate(targets):
            # Up to 256 causal context tokens, score each target exactly once in all arms.
            while len(ix):
                i=ix[ix<ix[0]+64];ix=ix[len(i):];end=int(i[-1]);start=max(0,end-256);x=torch.tensor([ids[start:end]]);pos=torch.tensor(i-start-1);y=torch.tensor([ids[int(t)] for t in i]);assert pos.min()>=0
                if a.repeat_loss:
                    prev=x[0,pos]; repeat=(prev==y)
                    counts[j]+=[int(repeat.sum()),len(y)]
                for k,m in enumerate(models):
                    logits=m.logits(x)[0,pos].float()
                    bits[j,k]+=F.cross_entropy(logits,y,reduction='sum').item()/math.log(2)
                    if a.repeat_loss:
                        z=logits.double(); prev_z=z.gather(1,prev[:,None]).flatten()
                        target_z=z.gather(1,y[:,None]).flatten(); all_lse=z.logsumexp(1)
                        z.scatter_(1,prev[:,None],-torch.inf); other_lse=z.logsumexp(1)
                        event=all_lse-torch.where(repeat,prev_z,other_lse)
                        identity=(other_lse-target_z)[~repeat]
                        parts[j,k]+=[event.sum().item()/math.log(2),identity.sum().item()/math.log(2)]
                if a.compare_context is not None:
                    short_start=max(0,end-a.compare_context)
                    sx=torch.tensor([ids[short_start:end]]); sp=torch.tensor(i-short_start-1)
                    assert sp.min()>=0
                    for k,m in enumerate(models):
                        short_bits[j,k]+=F.cross_entropy(m.logits(sx)[0,sp].float(),y,reduction='sum').item()/math.log(2)
        if a.repeat_loss:
            np.testing.assert_allclose(parts.sum(-1),bits,rtol=2e-6,atol=1e-5)
            repeat_rows.append((counts,parts))
        if a.compare_context is not None:short_totals.append(short_bits.sum(0))
        results.append((sizes,bits));excluded.add(key)
        if len(results)==32:break
assert len(results)==32
sizes=np.asarray([x[0] for x in results]);bits=np.asarray([x[1] for x in results]);rng=np.random.default_rng(45);reps=rng.integers(0,len(sizes),(10000,len(sizes)));bs=sizes.sum(1);bt=bits.sum(1);ratio=bt.sum(0)/bs.sum();delta=bt-bt[:,0:1];boots=delta[reps].sum(1)/bs[reps].sum(1)[:,None];o=dict(arms=[str(x) for x in a.arms],repos=len(results),arg_bytes=int(bs.sum()),slice_bytes=sizes.sum(0).tolist(),bpb=ratio.tolist(),first_last_bpb=(bits.sum(0)/sizes.sum(0)[:,None]).tolist(),delta_vs_first=(ratio-ratio[0]).tolist(),wins=(delta<0).sum(0).tolist(),paired_repo_bootstrap_95=np.quantile(boots,[.025,.975],axis=0).T.tolist())
effects=[]
if a.uniform_final_readout:
    native=bt[:,1]-bt[:,0]; uniform=bt[:,3]-bt[:,2]
    effects=[('native_group_gap',native),('uniform_group_gap',uniform),('change_in_group_gap',uniform-native),
             ('uniform_cost_block3',bt[:,2]-bt[:,0]),('uniform_cost_block6',bt[:,3]-bt[:,1])]
    o['readouts']=['native','native','uniform','uniform']
elif a.window_lag_interaction:
    short=bt[:,1]-bt[:,0]; wide=bt[:,3]-bt[:,2]
    effects=[('lag_at_32',short),('lag_at_64',wide),('wide_minus_short',wide-short)]
elif a.head_width_interaction or a.group_width_interaction:
    wide=bt[:,1]-bt[:,0]; narrow=bt[:,3]-bt[:,2]
    effects=([('head_wide',wide),('head_narrow',narrow),('head_narrow_minus_wide',narrow-wide)] if a.head_width_interaction else
             [('group_wide',wide),('group_narrow',narrow),('group_wide_minus_narrow',wide-narrow)])
for key,d in effects:
    draws=d[reps].sum(1)/bs[reps].sum(1)
    o[key]=dict(delta=float(d.sum()/bs.sum()), interval95=np.quantile(draws,[.025,.975]).tolist(), negative_repos=int((d<0).sum()))
if a.fresh_middle:o['middle_bpb']=o.pop('first_last_bpb')[0]
if a.compare_context is not None:
    short=np.asarray(short_totals); cost=short-bt
    def paired(d):
        draws=d[reps].sum(1)/bs[reps].sum(1)[:,None]
        return dict(bpb=(d.sum(0)/bs.sum()).tolist(),interval95=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    o.update(short_context=a.compare_context, short_bpb=(short.sum(0)/bs.sum()).tolist(),
             short_minus_long=paired(cost), interaction_vs_first=paired(cost-cost[:,0:1]))
if a.repeat_loss:
    counts,parts=map(np.stack,zip(*repeat_rows))
    d=parts-parts[:,:,:1,:]; denom=sizes.sum(0)
    ci=np.quantile(d[reps].sum(1)/sizes[reps].sum(1)[:,:,None,None], [.025,.975], axis=0)
    o.update(parts=['repeat_event','identity_given_nonrepeat'],repeat_total_counts=counts.sum(0).tolist(),
             part_bpb=(parts.sum(0)/denom[:,None,None]).tolist(),part_delta_95=ci.tolist())
if a.skip_middle_sha256:o.update(skipped_repos=len(skipped),skipped_panel_sha256=discovery.hexdigest())
o['panel_sha256']=panel.hexdigest();a.out.write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o),flush=True)
