"""Measure the same-merge-rank macro toggle on 128 held-out TRAIN sessions; no model logits."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'ink18-system-macro-60m'
sys.path.insert(0, str(BASE/'recipe'))
import train
from nanotb.bpb import plan, window_len
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans


def geometry(tok, ids, text, starts):
    assert tok.decode(ids) == text
    edges = np.r_[0, tok.pb_lens[ids].cumsum(dtype=np.int64)]
    assert edges[-1] == len(text.encode()) and np.all(np.diff(edges) > 0)
    w = plan(len(ids), window_len(SimpleNamespace(context=32768,bos_id=tok.bos_id), 32768), tok.bos_id, ids[0])
    idx = np.searchsorted(edges[1:], starts, side='right')
    hi = np.array([v[1] for v in w]); wi = hi.searchsorted(idx,side='right')
    lo = np.array([v[0] for v in w])[wi]
    assert np.all(lo <= idx) and np.all(idx < hi[wi])
    # Count real raw history before the token containing the argument's first byte.
    # Exclude artificial BOS and bytes of the target token, including any shell prefix.
    history = edges[idx] - edges[lo]
    return len(w), sum(b-a+int(pre) for a,b,_,pre in w), history, (lo==0)


def main():
    tokens, offsets = train.load_source_tokens('/data/train'); dec = train.SourceDecoder('/data/tokenizer/tokenizer.json')
    held = np.sort(np.random.default_rng(4906).choice(len(offsets),size=128,replace=False))
    tok = train.fit_copy_tokenizer(tokens,np.delete(offsets,held,axis=0),dec,target_vocab=32768,fit_docs=2800,seed=0,system_macro=True)
    print('BPE fitted outside the 128 evaluation sessions',flush=True)
    total = {a:dict(tokens=0, windows=0, input_positions=0, history_bytes_sum=0, starts_with_session_prefix=0) for a in ('macro','bypass')}
    more=less=same=arguments=0; deltas=[]
    for i in held:
        lo, hi = map(int,offsets[i]); text,bos,eos=dec.decode_body(tokens,lo,hi)
        text=('<|begin_of_text|>' if bos else '')+text+('<|end_of_text|>' if eos else '')
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        # Map character starts to UTF-8 positions in a single linear pass.
        starts=[]; prev=pos=0
        for a,b in spans:
            if b<=a: continue
            assert prev<=a
            pos+=len(text[prev:a].encode()); starts.append(pos); prev=a
        starts=np.asarray(starts,dtype=np.int64); arguments+=len(starts); hist={}
        for arm,ids in [('macro',tok.encode(text)),('bypass',tok._enc.encode(text,allowed_special='all'))]:
            nw,npos,h,first=geometry(tok,ids,text,starts); hist[arm]=h; t=total[arm]
            for k,v in [('tokens',len(ids)),('windows',nw),('input_positions',npos),('history_bytes_sum',h.sum()),('starts_with_session_prefix',first.sum())]: t[k]+=int(v)
        delta=hist['macro']-hist['bypass']; more+=int((delta>0).sum()); less+=int((delta<0).sum()); same+=int((delta==0).sum()); deltas.extend(delta.tolist())
    ref=json.loads((BASE/'coverage_32k_train_only.json').read_text()); assert total['macro']['tokens']==ref['macro_on'] and total['bypass']['tokens']==ref['macro_bypass']
    assert arguments>0 and more+same+less==arguments
    out=dict(sessions=len(held),argument_starts=arguments,totals=total,macro_more_equal_less=[more,same,less],median_history_delta_bytes=float(np.median(deltas)),mean_history_delta_bytes=float(np.mean(deltas)),scope='same-rank substitution on training text; geometric context only; neither latency nor BPB')
    print(json.dumps(out,indent=2),flush=True); (HERE/'result.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
