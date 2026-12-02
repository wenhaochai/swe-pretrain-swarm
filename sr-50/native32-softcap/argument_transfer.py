"""Small matched native TRAIN-only generalization screen. Invoke once per recipe."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), '/task']
import model as M
import train as T
from nanotb import score
from nanotb.appl import decode_offsets


def main(out):
    torch.set_num_threads(1); torch.manual_seed(0)
    cfg=dict(M.CONFIG, hidden=32, inter=64, layers=2, heads=4, kv_heads=4, head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(0); opt=T.MuonH(net); head=net.lm_head.weight
    if '--roll-head' in sys.argv[3:]:
        with torch.no_grad():
            original=head.clone(); head.copy_(original.roll(1,0))
            assert torch.equal(head.roll(-1,0),original) and not torch.equal(head,original)
    scorer=M._M(net,Tokenizer.from_file('/data/tokenizer/tokenizer.json'),torch.device('cpu'),64)
    src=T.load_tokens('/data/train'); offsets=np.load('/data/train/offsets.npy'); panel={}; windows=[]
    rng=np.random.default_rng(500); draw=np.random.default_rng(501); n=64
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line); key=row.get('repo_key')
            if not key or key in panel: continue
            if len(panel)<8:
                text=row['text']; ids=scorer.tokenize(text); off=decode_offsets(scorer,ids,text)
                a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
                valid=np.flatnonzero(np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])); valid=valid[valid>=n]
                if len(valid)<4: continue
                j=draw.choice(valid,4,replace=False); panel[key]=[torch.tensor(ids[k-n:k+1]) for k in j]
            else:
                lo,hi=map(int,offsets[i]);
                if hi-lo<n: continue
                # Confirm the packed session indexed by the JSON stream is the same text.
                ids=scorer.tokenize(row['text']); packed=src[lo:hi]
                assert np.array_equal(ids,packed) or np.array_equal(ids,packed[1:-1]) or np.array_equal(ids,packed[:-1]) or np.array_equal(ids,packed[1:])
                j=int(rng.integers(lo,hi-n+1)); windows.append(torch.tensor(src[j:j+n].astype(np.int64)))
                if len(windows)==128: break
    assert len(windows)==128 and len(panel)==8
    digest=lambda xs:hashlib.sha256(torch.stack(xs).numpy().tobytes()).hexdigest()
    base_digest=digest(windows)
    mix='--extra-quarter' in sys.argv[3:]
    if mix:
        assert '--roll-head' not in sys.argv[3:]
        extra_rng=np.random.default_rng(502); used=0; keys=set(); original=list(windows)
        with gzip.open('/data/train/extra/a/sessions.jsonl.gz','rt') as f:
            for line in f:
                row=json.loads(line); key=row.get('repo_key')
                if not key or key in panel: continue
                ids=scorer.tokenize(row['text'])
                if not ids: continue
                if ids[0]!=M.BOS_ID: ids.insert(0,M.BOS_ID)
                if ids[-1]!=M.EOS_ID: ids.append(M.EOS_ID)
                if len(ids)<n: continue
                at=int(extra_rng.integers(len(ids)-n+1)); windows[4*used+3]=torch.tensor(ids[at:at+n]); keys.add(key); used+=1
                if used==len(windows)//4: break
        assert used==32 and all(torch.equal(a,b) for i,(a,b) in enumerate(zip(original,windows)) if i%4!=3)
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); w=torch.ones(n); w[-1]=0; gw=torch.empty_like(head)
    crossed='--cross-readout' in sys.argv[3:]; alternate=[]
    @torch.no_grad()
    def assess():
        alt_rows=[]
        rows=[]
        for seqs in panel.values():
            vals=[]; other=[]
            for seq in seqs:
                z=scorer.logits(seq[None,:-1])[0,-1].double(); vals.append(float(z.logsumexp(0)-z[seq[-1]])/np.log(2))
                if crossed:
                    ids=seq[:-1]; cu,mx=M.doc_boundaries(ids[None]); h=net.hidden(ids,co,si,cu,mx)
                    raw=(h@head.bfloat16().T)[-1].float(); cap=23.*torch.sigmoid((raw+5.)/7.5)
                    native,alt=(cap,raw) if hasattr(M,'softcap_unit') else (raw,cap)
                    assert torch.equal(z,native.double()); alt=alt.double(); other.append(float(alt.logsumexp(0)-alt[seq[-1]])/np.log(2))
            rows.append(np.mean(vals))
            if crossed: alt_rows.append(np.mean(other))
        if crossed: alternate.append(alt_rows)
        return rows
    before=assess()
    for step,x in enumerate(windows):
        net.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,co,si,cu,mx)
        loss=T.ChunkedCE.apply(h,head,x.roll(-1),w,16,gw); assert loss.isfinite(); loss.backward(); head.grad=gw
        factor=T.lr_factor(step,len(windows)); opt.step(.01*factor,.004*factor)
    after=assess(); assert np.isfinite(after).all()
    result=dict(updates=len(windows),input_tokens=n*len(windows),windows_digest=digest(windows),panel_digest=digest([x for ss in panel.values() for x in ss]),targets_per_repo=4,initial_bits_per_target=before,final_bits_per_target=after)
    if crossed:
        arm='softcap' if hasattr(M,'softcap_unit') else 'control'
        recorded=json.loads((Path(__file__).parent/f'transfer_{arm}.json').read_text()); assert result==recorded
        result.update(training_arm=arm,alternate_initial=alternate[0],alternate_final=alternate[1])
    if mix:
        control=json.loads((Path(__file__).parent/'transfer_control.json').read_text())
        assert base_digest==control['windows_digest'] and result['panel_digest']==control['panel_digest'] and before==control['initial_bits_per_target']
        delta=np.subtract(after,control['final_bits_per_target']); result.update(extra_sessions=used,extra_repos=len(keys),original_windows_digest=base_digest,mean_delta_vs_control=float(delta.mean()),repos_improved=int((delta<0).sum()))
    if '--roll-head' in sys.argv[3:]:
        control=json.loads((Path(__file__).parent/'transfer_control.json').read_text())
        assert all(result[k]==control[k] for k in ('updates','input_tokens','windows_digest','panel_digest','targets_per_repo'))
        delta=np.subtract(after,control['final_bits_per_target'])
        result.update(head_row_shift=1,mean_delta_vs_control=float(delta.mean()),repos_improved=int((delta<0).sum()))
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
