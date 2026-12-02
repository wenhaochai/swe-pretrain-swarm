"""Paired replication on new TRAIN repos/windows; no weights or data enter recipe/."""
import gzip
import json
import sys
from pathlib import Path
from itertools import islice
import hashlib

import numpy as np
import torch
from tokenizers import Tokenizer
sys.path[:0]=[str(Path(sys.argv[1]).resolve()),'/task']
import model as M
import train as T
from nanotb import score
from nanotb.appl import decode_offsets


def rows(path):
    with gzip.open(path,'rt') as f:
        for line in f: yield json.loads(line)


def main(out):
    repeat="--crop-replication" in sys.argv[3:]; seed=2 if repeat else 1
    torch.set_num_threads(1); torch.manual_seed(seed); n=64
    cfg=dict(M.CONFIG,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); ds=Path('/data/train'); src=T.load_tokens(ds); bounds=np.load(ds/'offsets.npy')
    model=M.Qwen3(cfg); scorer=M._M(model,tok,torch.device('cpu'),n)
    base=enumerate(rows(ds/'sessions.jsonl.gz')); extra=rows(ds/'extra/a/sessions.jsonl.gz')
    excluded={row.get('repo_key') for _,row in islice(base,4096 if repeat else 1024)}; excluded.update(row.get('repo_key') for row in islice(extra,256))
    weighted="--arg-weight" in sys.argv[3:]; weights=[]
    crop=repeat or "--arg-crop" in sys.argv[3:]; assert not (crop and weighted)
    crop_rng=np.random.default_rng(702 if repeat else 602); original=[]; changed=old_targets=0
    rng=np.random.default_rng(701 if repeat else 601); panel={}; fit=[]
    for i,row in base:
        key=row.get('repo_key')
        if not key or key in panel: continue
        if len(panel)<16:
            if key in excluded: continue
            text=row['text']; ids=scorer.tokenize(text); offsets=decode_offsets(scorer,ids,text)
            a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
            valid=np.flatnonzero(np.logical_and.reduce([score.model_output_mask(text,offsets,v) for v in (a,c,s)])); valid=valid[valid>=n]
            if len(valid)<16: continue
            panel[key]=[torch.tensor(ids[j-n:j+1]) for j in rng.choice(valid,16,replace=False)]
        else:
            lo,hi=map(int,bounds[i]);
            if hi-lo<n: continue
            j=int(rng.integers(lo,hi-n+1)); fit.append(torch.tensor(src[j:j+n].astype(np.int64)))
            if weighted or crop:
                text=row['text']; ids=scorer.tokenize(text); packed=src[lo:hi]
                pad=next((left for left,right in ((0,0),(1,1),(0,1),(1,0)) if np.array_equal(ids,packed[left:len(packed)-right])),None)
                assert pad is not None
                a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c); off=decode_offsets(scorer,ids,text)
                mask=np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])
                if crop:
                    original.append(fit[-1]); positions=np.arange(j-lo+1,j-lo+n)-pad
                    old_targets+=int(mask[positions[(positions>=0)&(positions<len(ids))]].sum())
                    if len(fit)%4==0:
                        eligible=np.flatnonzero(mask)+lo+pad; eligible=eligible[eligible>=lo+n-1]
                        if len(eligible):
                            start=int(crop_rng.choice(eligible))-n+1; changed+=int(start!=j); j=start
                            fit[-1]=torch.tensor(src[j:j+n].astype(np.int64))
                pos=np.arange(j-lo+1,j-lo+n)-pad; valid=(pos>=0)&(pos<len(ids)); sel=np.zeros(n,dtype=np.float32)
                sel[np.flatnonzero(valid)]=mask[pos[valid]]; w=torch.from_numpy(1+3*sel); w[-1]=0; weights.append(w)
            if len(fit)==128: break
    assert len(panel)==16 and len(fit)==128 and not panel.keys() & excluded
    slope_probe='--softcap-slope' in sys.argv[3:]; assert not (slope_probe and (weighted or crop))
    if not (weighted or crop or slope_probe):
        mix=fit.copy(); used=0
        for row in extra:
            if not row.get('repo_key') or row['repo_key'] in panel: continue
            ids=scorer.tokenize(row['text'])
            if not ids: continue
            if ids[0]!=M.BOS_ID: ids.insert(0,M.BOS_ID)
            if ids[-1]!=M.EOS_ID: ids.append(M.EOS_ID)
            if len(ids)<n: continue
            j=int(rng.integers(len(ids)-n+1)); mix[4*used+3]=torch.tensor(ids[j:j+n]); used+=1
            if used==32: break
        assert used==32 and sum(torch.equal(x,y) for x,y in zip(fit,mix))==96
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); w=torch.ones(n); w[-1]=0
    p0=1/(1+np.exp(-5/7.5)); slope=(23/7.5)*p0*(1-p0); probes=[]
    @torch.no_grad()
    def evaluate():
        means=[]; arms={name:[] for name in ('capped','linear','restored')}
        for samples in panel.values():
            data=torch.stack(samples); x=data[:,:-1].contiguous(); cu,mx=M.doc_boundaries(x); h=model.hidden(x.flatten(),co.repeat(len(x),1),si.repeat(len(x),1),cu,mx).view(len(x),n,-1)
            z=(h[:,-1]@model.lm_head.weight.bfloat16().T).double(); bits=(z.logsumexp(1)-z.gather(1,data[:,-1:])[:,0])/np.log(2); means.append(float(bits.mean()))
            if slope_probe:
                cap=(23*torch.sigmoid((z.float()+5)/7.5)).double()
                for name,v in [('capped',cap),('linear',slope*z),('restored',(cap-23*p0)/slope)]:
                    loss=(v.logsumexp(1)-v.gather(1,data[:,-1:])[:,0])/np.log(2); arms[name].append(float(loss.mean()))
        if slope_probe: probes.append(arms)
        return means
    curves=[]
    for windows in ([original,fit] if repeat else [fit] if weighted or crop or slope_probe else [fit,mix]):
        model.init_weights(seed); model.zero_grad(set_to_none=True); opt=T.MuonH(model); head=model.lm_head.weight; gw=torch.empty_like(head); before=evaluate()
        for step,x in enumerate(windows):
            model.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(x[None]); h=model.hidden(x,co,si,cu,mx); loss=T.ChunkedCE.apply(h,head,x.roll(-1),weights[step] if weighted else w,16,gw); assert loss.isfinite(); loss.backward(); head.grad=gw; f=T.lr_factor(step,128); opt.step(.01*f,.004*f)
        curves.append([before,evaluate()])
    digest=lambda x:hashlib.sha256(torch.stack(x).numpy().tobytes()).hexdigest()
    if slope_probe:
        ref=json.loads((Path(__file__).parent/'extra_replication.json').read_text()); assert digest(fit)==ref['original_digest'] and digest([x for ss in panel.values() for x in ss])==ref['panel_digest']; assert curves[0]==[ref['initial'],ref['control']]
        result=dict(seed=seed,updates=len(fit),targets_per_repo=16,slope=slope,initial=dict(raw=curves[0][0],**probes[0]),final=dict(raw=curves[0][1],**probes[1]),windows_digest=digest(fit),panel_digest=ref['panel_digest'])
    elif repeat:
        assert curves[0][0]==curves[1][0] and changed==sum(not torch.equal(a,b) for a,b in zip(original,fit))
        ws=torch.stack(weights); delta=np.subtract(curves[1][1],curves[0][1]); assert np.isfinite(delta).all()
        result=dict(seed=seed,updates=len(fit),tokens_per_update=n,targets_per_repo=16,changed_windows=changed,
                    original_targets=old_targets,argument_targets=int((ws==4).sum()),ce_targets=int((ws>0).sum()),
                    original_digest=digest(original),input_digest=digest(fit),panel_digest=digest([x for ss in panel.values() for x in ss]),
                    first_excluded_sessions=4096,initial=curves[0][0],control=curves[0][1],cropped=curves[1][1],
                    mean_delta=float(delta.mean()),repos_improved=int((delta<0).sum()))
    elif weighted or crop:
        ref=json.loads((Path(__file__).parent/'extra_replication.json').read_text()); assert ref['original_digest']==digest(original if crop else fit) and ref['panel_digest']==digest([x for ss in panel.values() for x in ss]) and ref['initial']==curves[0][0]
        delta=np.subtract(curves[0][1],ref['control']); ws=torch.stack(weights); assert (ws==4).any() and (ws[:,-1]==0).all()
        result=dict(seed=1,updates=len(fit),input_digest=digest(fit),panel_digest=ref['panel_digest'],affected_windows=int((ws==4).any(1).sum()),argument_targets=int((ws==4).sum()),ce_targets=int((ws>0).sum()),control=ref['control'],weighted=curves[0][1],mean_delta=float(delta.mean()),repos_improved=int((delta<0).sum()))
        if crop:
            result['cropped']=result.pop('weighted'); result.update(original_digest=digest(original),changed_windows=changed,original_targets=old_targets)
            assert old_targets==json.loads((Path(__file__).parent/'argument_weight.json').read_text())['argument_targets']
    else:
        assert curves[0][0]==curves[1][0]; delta=np.subtract(curves[1][1],curves[0][1]); digest=lambda x:hashlib.sha256(torch.stack(x).numpy().tobytes()).hexdigest()
        result=dict(seed=1,updates=128,tokens_per_update=n,targets_per_repo=16,original_digest=digest(fit),mix_digest=digest(mix),panel_digest=digest([x for ss in panel.values() for x in ss]),initial=curves[0][0],control=curves[0][1],mix=curves[1][1],mean_delta=float(delta.mean()),repos_improved=int((delta<0).sum()))
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
