"""Train-only coverage probe, no artifacts. Arguments: recipe_dir data_root [seed].
Line tokens are conceptual substitutions inside non-scored system/tool messages only.
Intersect source tokenizer boundaries exactly; keep newline separators and every scored token.
"""
import collections
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [sys.argv[1], '/task']
from train import SourceDecoder, load_source_tokens, fit_copy_tokenizer
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans

HDR = re.compile(r'<\|start_header_id\|>(system|tool)<\|end_header_id\|>')
LINE = re.compile(r'(?<=\n)[^\r\n<>]{12,512}(?=\r?\n)')


def candidates(text, ids, starts):
    # starts are byte offsets, and all candidate lines avoid role/special delimiters.
    for h in HDR.finditer(text):
        end = text.find('<|eot_id|>', h.end())
        if end < 0:
            continue
        for m in LINE.finditer(text, h.end(), end):
            yield m.start(), m.end(), h[1], m[0]


def encode_record(text,tok):
    ids = np.array(tok.encode(text), np.int32)
    starts = np.r_[0,np.cumsum(tok.pb_lens[ids],dtype=np.int64)]
    chars = np.frombuffer(text.encode('utf-32-le'),dtype='<u4')
    c2b = np.r_[0,np.cumsum(1+(chars>=128).astype(np.int32)+(chars>=2048)+(chars>=65536))]
    assert starts[-1] == c2b[-1]
    matches = list(candidates(text,ids,starts))
    if matches:
        bb = c2b[np.array([(a,b) for a,b,_,_ in matches])]; ix=np.searchsorted(starts,bb)
        valid=(starts[ix]==bb).all(axis=1)&(ix[:,1]-ix[:,0]>=3)
        matches=[(int(lo),int(hi),role,line) for (lo,hi),(_,_,role,line),v in zip(ix,matches,valid) if v]
    return ids, starts, c2b, matches


def bounds(n):
    # Both schemes start with original BOS. Compare actual judge window starts, not idealized rolling contexts.
    lo=np.zeros(n,np.int64)
    for a,b,s,_ in plan(n,32767,0,0): lo[s:b]=a
    return lo


def run(src,root,seed):
    toks,off=load_source_tokens(root/'train'); dec=SourceDecoder(root/'tokenizer/tokenizer.json')
    rng=np.random.default_rng(seed); sampled=rng.permutation(len(off))[:704]
    fit_idx,eval_idx=sampled[:576],sampled[576:]; assert not set(fit_idx)&set(eval_idx)
    tok=fit_copy_tokenizer(toks,off,dec,32768,256,seed,exclude_src_set=set(eval_idx),slice_toks=2048,max_mb=8)
    def doc(d):
        a,b=off[d]; s,hb,he=dec.decode_body(toks,int(a),int(b))
        return ('<|begin_of_text|>' if hb else '')+s
    savings=collections.Counter(); dfs=collections.Counter()
    for d in fit_idx:
        _,_,_,matches=encode_record(doc(d),tok); keys=set()
        for a,b,r,k in matches: savings[k]+=b-a-1; keys.add(k)
        dfs.update(keys)
    keys={k for k,_ in savings.most_common() if dfs[k]>=4}
    table=set(sorted(keys,key=lambda k:(-savings[k],k))[:2048]); print('fit',len(fit_idx),'eval',len(eval_idx),'vocab_actual',tok.vocab_size,'line_vocab',len(table),flush=True)
    rows=[]
    for d in eval_idx:
        text=doc(d); ids,starts,c2b,matches=encode_record(text,tok)
        # Check all eligible runs are disjoint. Omit cases of embedded header-shaped text in context.
        chosen=[]; prev=0
        for a,b,r,k in matches:
            if k in table and a>=prev: chosen.append((a,b,r)); prev=b
        keep=np.ones(len(ids),bool); saved=collections.Counter()
        for a,b,r in chosen: keep[a+1:b]=False; saved[r]+=b-a-1
        mask=np.zeros(len(ids),bool)
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        for a,b in spans:
            # Include wholly contained base tokens. The probe's reported sample unit is a token, not bits/byte.
            i=starts.searchsorted(c2b[a]); j=starts.searchsorted(c2b[b],side='right')-1; mask[i:j]=True
        if np.any(mask&~keep): raise ValueError('context compression changed argument tokens')
        pos=np.flatnonzero(mask); i2b=np.flatnonzero(keep); b2i=np.cumsum(keep)-1
        base=bounds(len(ids))[pos]; new=i2b[bounds(len(i2b))[b2i[pos]]]; gain=base-new
        # Actual input history lengths in original token units; window alignment can shift in either direction.
        rows.append([len(ids),len(i2b),len(pos),saved['system'],saved['tool'],sum(gain),sum(gain>0),sum(gain<0),sum((pos-base)>=16384),sum(np.maximum(gain,0)),sum(np.maximum(-gain,0))])
    rows=np.array(rows,dtype=np.int64); print('sum',rows.sum(0).tolist()); n,m,k,ss,ts,g,win,lose,long,gp,gm=rows.sum(0); print(f'saved={(n-m)/n:.6f} role_share={ss/max(1,n-m):.6f} mean_extra_context={g/k:.1f} gain/lose/same={win/k:.4f}/{lose/k:.4f}/{1-(win+lose)/k:.4f} long={long/k:.4f} positive_negative_magnitudes={gp/k:.1f}/{gm/k:.1f}')


if __name__=='__main__': run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 5454)
