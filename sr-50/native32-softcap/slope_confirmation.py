"""Confirm the fixed unit-slope scoring rule after 512 ordinary CE updates."""
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from extra_replication import M,T,rows,Tokenizer,score,decode_offsets


def main(out):
    replicate='--budget-replication' in sys.argv[3:]; extended='--extend-budget' in sys.argv[3:]; n=64; seed=5 if replicate else 4; updates=579 if extended else 512; torch.set_num_threads(1); torch.manual_seed(seed)
    shuffled='--shuffle-order' in sys.argv[3:]; fit_keys=[]
    if shuffled: assert replicate and not extended
    if replicate: assert set(sys.argv[3:]) <= {'--budget-replication','--extend-budget','--shuffle-order'}
    excluded_count=12288 if replicate else 8192
    ds=Path('/data/train'); src=T.load_tokens(ds); bounds=np.load(ds/'offsets.npy')
    model=M.Qwen3(dict(M.CONFIG,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)); model.init_weights(seed)
    cap_fit='--cap-fit' in sys.argv[3:]; assert cap_fit==hasattr(M,'softcap_unit') and T.M is M
    whole='--whole-args' in sys.argv[3:]; span_rng=np.random.default_rng(910); calls=[]
    if cap_fit: assert set(sys.argv[3:])<= {'--cap-fit','--whole-args'}
    hotter='--query-gain' in sys.argv[3:]
    if hotter:
        assert '--swa' not in sys.argv[3:]; initial={k:v.clone() for k,v in model.state_dict().items()}
        with torch.no_grad():
            for block in model.layers: block.q_norm.fill_(2**.5)
        changed=[k for k,v in model.state_dict().items() if not torch.equal(v,initial[k])]; assert changed==[f'layers.{i}.q_norm' for i in range(len(model.layers))]; del initial
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); scorer=M._M(model,tok,torch.device('cpu'),n)
    data=enumerate(rows(ds/'sessions.jsonl.gz')); excluded={r.get('repo_key') for _,r in islice(data,excluded_count)}
    panel={}; fit=[]; rng=np.random.default_rng(1004 if replicate else 904); fit_rng=np.random.default_rng(1005 if replicate else 905)
    for i,r in data:
        key=r.get('repo_key')
        if not key or key in panel: continue
        if len(panel)<16:
            if key in excluded: continue
            text=r['text']; ids=scorer.tokenize(text); off=decode_offsets(scorer,ids,text); a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
            valid=np.flatnonzero(np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])); valid=valid[valid>=n]
            if len(valid)<16: continue
            panel[key]=torch.tensor([ids[j-n:j+1] for j in rng.choice(valid,16,replace=False)])
            if whole:
                for idx in span_rng.permutation(len(s)):
                    span=[s[idx]]; js=np.flatnonzero(score.model_output_mask(text,off,span));
                    if len(js) and js[0]>=n:
                        assert np.isin(js,valid).all(); calls.append((torch.tensor(ids),js,score.span_bytes(text,span))); break
                else: raise ValueError('no complete eligible argument in panel session')
        else:
            lo,hi=map(int,bounds[i]);
            if hi-lo<n: continue
            j=int(fit_rng.integers(lo,hi-n+1)); fit.append(torch.tensor(src[j:j+n].astype(np.int64)))
            if shuffled: fit_keys.append(key)
            if len(fit)==updates: break
    if shuffled:
        original=list(fit); order=np.random.default_rng(917).permutation(len(fit)); assert np.array_equal(np.sort(order),np.arange(updates)); fit=[original[i] for i in order]
        keys=np.array(fit_keys); adjacent=lambda a:int((a[1:]==a[:-1]).sum()); same_repo=[adjacent(keys),adjacent(keys[order])]
    assert len(panel)==16 and not panel.keys() & excluded and len(fit)==updates
    co,si=M.rope_tables(n,8,model.c['rope_theta'],'cpu'); head=model.lm_head.weight; p0=1/(1+np.exp(-5/7.5)); slope=23/7.5*p0*(1-p0)
    @torch.no_grad()
    def evaluate():
        arms={k:[] for k in ('raw','capped','linear','restored')}
        for seq in panel.values():
            x=seq[:,:-1].contiguous(); cu,mx=M.doc_boundaries(x); h=model.hidden(x.flatten(),co.repeat(len(x),1),si.repeat(len(x),1),cu,mx).reshape(len(x),n,-1)
            z=(h[:,-1]@head.bfloat16().T).double(); cap=(23*torch.sigmoid((z.float()+5)/7.5)).double()
            for name,v in [('raw',z),('capped',cap),('linear',slope*z),('restored',(cap-23*p0)/slope)]:
                bits=(v.logsumexp(1)-v.gather(1,seq[:,-1:])[:,0])/np.log(2); assert bits.isfinite().all(); arms[name].append(float(bits.mean()))
        return arms
    swa='--swa' in sys.argv[3:]; take=(416,448,480,512); summed={}; members={}
    opt=T.MuonH(model); gw=torch.empty_like(head); w=torch.ones(n); w[-1]=0; checkpoints={0:evaluate()}
    for step,x in enumerate(fit):
        model.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(x[None]); h=model.hidden(x,co,si,cu,mx); loss=T.ChunkedCE.apply(h,head,x.roll(-1),w,16,gw); assert loss.isfinite(); loss.backward(); head.grad=gw; f=T.lr_factor(step,updates); opt.step(.01*f,.004*f)
        if step+1 in (128,512,updates): checkpoints[step+1]=evaluate()
        if swa and step+1 in take:
            members[step+1]=(checkpoints[step+1] if step+1 in checkpoints else evaluate())['raw']
            for name,tensor in model.state_dict().items():
                assert tensor.dtype==torch.float32
                if name in summed: summed[name].add_(tensor)
                else: summed[name]=tensor.clone()
    end=checkpoints[updates]; d=np.subtract(end['restored'],end['raw']); interval=np.quantile(np.random.default_rng(906).choice(d,(10000,len(d))).mean(1),[.025,.975]); digest=lambda x:hashlib.sha256(torch.stack(x).numpy().tobytes()).hexdigest()
    report=dict(seed=seed,context=n,updates=updates,targets_per_repo=16,slope=slope,panel_digest=digest(list(panel.values())),fit_digest=digest(fit),excluded_prefix=8192,checkpoints=checkpoints,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist(),gate=bool(interval[1]<0))
    if swa:
        ref=json.loads((Path(__file__).parent/'slope_confirmation.json').read_text()); assert report['panel_digest']==ref['panel_digest'] and report['fit_digest']==ref['fit_digest'] and members[512]==ref['checkpoints']['512']['raw']
        assert tuple(members)==take; last={k:t.clone() for k,t in model.state_dict().items()}
        model.load_state_dict({k:t/len(take) for k,t in summed.items()}); averaged=evaluate()['raw']; model.load_state_dict(last); assert evaluate()['raw']==members[512]
        d=np.subtract(averaged,members[512]); interval=np.quantile(np.random.default_rng(907).choice(d,(10000,len(d))).mean(1),[.025,.975]); report={k:report[k] for k in ('seed','context','updates','targets_per_repo','panel_digest','fit_digest')}; report.update(snapshots=members,averaged=averaged,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist(),gate=bool(interval[1]<0))
    if hotter:
        ref=json.loads((Path(__file__).parent/'slope_confirmation.json').read_text()); assert all(report[k]==ref[k] for k in ('seed','panel_digest','fit_digest','updates','context','targets_per_repo'))
        raw={s:c['raw'] for s,c in checkpoints.items()}; d=np.subtract(raw[updates],ref['checkpoints'][str(updates)]['raw']); interval=np.quantile(np.random.default_rng(908).choice(d,(10000,len(d))).mean(1),[.025,.975]); report={k:report[k] for k in ('seed','context','updates','targets_per_repo','panel_digest','fit_digest')}; report.update(raw=raw,changed_init=changed,start_gain=2**.5,end_gains=[float(b.q_norm.detach().mean()) for b in model.layers],delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist(),gate=bool(interval[1]<0))
    if cap_fit:
        ref=json.loads((Path(__file__).parent/'slope_confirmation.json').read_text()); assert all(report[k]==ref[k] for k in ('seed','panel_digest','fit_digest','updates','context','targets_per_repo')) and checkpoints[0]==ref['checkpoints']['0']
        crossed={s:{fit:{r:v[r] for r in ('raw','capped')} for fit,v in [('plain_fit',ref['checkpoints'][str(s)]),('cap_fit',c)]} for s,c in checkpoints.items()}
        d=np.subtract(crossed[updates]['cap_fit']['capped'],crossed[updates]['plain_fit']['raw']); interval=np.quantile(np.random.default_rng(909).choice(d,(10000,len(d))).mean(1),[.025,.975]); report={k:report[k] for k in ('seed','context','updates','targets_per_repo','panel_digest','fit_digest')}; report.update(crossed=crossed,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist(),gate=bool(interval[1]<0))
    if whole:
        assert not hotter and not swa and len(calls)==16
        ref=json.loads((Path(__file__).parent/('cap_fit_512.json' if cap_fit else 'slope_confirmation.json')).read_text()); arm='capped' if cap_fit else 'raw'; native=ref['crossed']['512']['cap_fit'][arm] if cap_fit else ref['checkpoints']['512'][arm]; assert end[arm]==native and report['fit_digest']==ref['fit_digest'] and report['panel_digest']==ref['panel_digest']
        lengths=[]; tokens=[]; sha=hashlib.sha256(); history='--history' in sys.argv[3:]; assert not (history and cap_fit)
        spans=(1,8,32,n) if history else (n,); by_history={k:[] for k in spans}
        with torch.no_grad():
            for ids,js,size in calls:
                totals={k:0. for k in spans}; sha.update(np.asarray([size,len(js)],dtype='<i8').tobytes())
                for start in range(0,len(js),16):
                    seq=ids[torch.from_numpy(js[start:start+16])[:,None]+torch.arange(-n,1)]; sha.update(seq.numpy().tobytes())
                    for k in spans:
                        x=seq[:,n-k:n].contiguous(); cu,mx=M.doc_boundaries(x); h=model.hidden(x.flatten(),co[:k].repeat(len(x),1),si[:k].repeat(len(x),1),cu,mx).reshape(len(x),k,-1)
                        z=(h[:,-1]@head.bfloat16().T).float(); z=(23*M.softcap_unit(z) if cap_fit else z).double(); loss=(z.logsumexp(1)-z.gather(1,seq[:,-1:])[:,0])/np.log(2); assert loss.isfinite().all(); totals[k]+=loss.sum().item()
                for k in spans: by_history[k].append(totals[k])
                lengths.append(size); tokens.append(len(js))
        bits=by_history[n]; report={k:report[k] for k in ('seed','context','updates','panel_digest','fit_digest')}; report.update(arm=arm,whole_digest=sha.hexdigest(),bits=bits,bytes=lengths,tokens=tokens,pooled=sum(bits)/sum(lengths))
        if history:
            ref=json.loads((Path(__file__).parent/'whole_plain.json').read_text()); assert report==ref; report.update(history_bits=by_history)
    if replicate:
        report={k:report[k] for k in ('seed','context','updates','targets_per_repo','panel_digest','fit_digest')}; report.update(prefix_digest=digest(fit[:512]),excluded_prefix=excluded_count,raw={s:v['raw'] for s,v in checkpoints.items()})
    elif extended:
        ref=json.loads((Path(__file__).parent/'slope_confirmation.json').read_text()); prefix=digest(fit[:512]); assert prefix==ref['fit_digest'] and report['panel_digest']==ref['panel_digest'] and checkpoints[0]==ref['checkpoints']['0']
        baseline=ref['checkpoints']['512']['raw']; raw={s:v['raw'] for s,v in checkpoints.items()}; d=np.subtract(raw[updates],baseline); interval=np.quantile(np.random.default_rng(914).choice(d,(10000,len(d))).mean(1),[.025,.975]); report={k:report[k] for k in ('seed','context','updates','targets_per_repo','panel_digest','fit_digest')}; report.update(prefix_digest=prefix,baseline=baseline,raw=raw,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist(),gate=bool(interval[1]<0))
    if shuffled:
        ref=json.loads((Path(__file__).parent/'budget_replication_512.json').read_text()); assert digest(original)==ref['fit_digest'] and report['panel_digest']==ref['panel_digest'] and report['raw'][0]==ref['raw']['0']; d=np.subtract(report['raw'][updates],ref['raw'][str(updates)]); interval=np.quantile(np.random.default_rng(918).choice(d,(10000,len(d))).mean(1),[.025,.975]); report.update(original_digest=digest(original),adjacent_same_repo=same_repo,shuffle_seed=917,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist())
    with out.open('x') as fp: json.dump(report,fp,indent=2); fp.write('\n')
    print('endpoint',np.mean(report['raw'][updates]) if replicate else report['pooled'] if whole else (report['delta'],report['wins'],report['interval'],report['gate']),flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
