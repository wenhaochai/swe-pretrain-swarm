"""Reconstruct the prior 96-token eval panels; audit tokenizer/mask only, no model scores."""
from pathlib import Path
import os, sys, gzip, zlib
from collections import Counter
from types import SimpleNamespace
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study as S
from nanotb.appl import decode_offsets

def legacy_training(tok,fit):
    count=Counter(); lens=tok.pb_lens
    for o in S.sessions():
        if not o.get('resolved') or S.repo(o) not in fit: continue
        occurrences={}; text=o['text']; calls=S.score.tool_call_spans(text,S.score.assistant_spans(text)); args=S.score.tool_args_spans(text,calls)
        for snip,ab0,ab1 in S.R.extract_snippets_from_session(text):
            ids=tok.encode(snip)
            if len(ids)<24:continue
            trim=max(0,len(ids)-95); ends=np.cumsum(lens[ids]); starts=ends-lens[ids]; old=((ends>ab0)&(starts<ab1))[trim:]
            if old.sum()<4:continue
            # Locate by the unique enclosing match, not the argument's literal contents.
            matches=[m for m in S.R.RE_TC.finditer(text) if text[max(0,m.start()-900):m.end()]==snip]; assert matches
            # On repeated byte-identical snippets use occurrence rank in session.
            occ=occurrences.get(snip,0);m=matches[min(occ,len(matches)-1)];occurrences[snip]=occ+1
            st=max(0,m.start()-900); ss=[(a-st,b-st) for a,b in args if m.start()<=a<b<=m.end()];off=np.asarray(tok.token_offsets(snip)); new=S.score.model_output_mask(snip,off,ss)[trim:]
            count['windows']+=1;count['windows_with_non_argument_upweights']+=int(np.any(old & ~new));count['extra_upweighted_tokens']+=int((old & ~new).sum());count['missing_argument_tokens']+=int((new & ~old).sum());count['windows_outside_scored_calls']+=int(not ss);count['old_upweighted_tokens']+=int(old.sum());count['judge_argument_tokens_in_tail']+=int(new.sum())
            if count['windows']==640:return count

    raise ValueError('too few windows')

def main(out):
    it=S.sessions();tok,fit,_=S.original_pool(it)
    with gzip.open(S.DATA,'rt') as f:old=S.G.old_pool(f)
    audit=[Counter(),Counter()]; train=legacy_training(tok,fit)
    for stage in range(10):
        cnt=[Counter(),Counter()]
        for o in it:
            k=S.repo(o);i=zlib.crc32(k.encode())%2
            if not o.get('resolved') or k=='unknown' or k in old or sum(cnt[i].values())==60 or cnt[i][k]==3:continue
            text=o['text']; full=None
            for c in S.score.tool_call_spans(text,S.score.assistant_spans(text)):
                ss=S.score.tool_args_spans(text,[c]);rec=S.G.pack(tok,text,c,ss[0]) if ss else None
                if rec is None:continue
                cnt[i][k]+=1
                if stage==9:
                    if full is None:
                        full=np.asarray(tok.encode(text));off=decode_offsets(SimpleNamespace(detokenize=tok.decode),full.tolist(),text);assert off is not None
                    (arr,n,pos),nb=rec; a,b=ss[0]; mask=S.score.model_output_mask(text,off,ss)
                    start=c[0]-min(900,c[0]); snip=text[start:c[1]];qual=n-1
                    audit[i]['calls']+=1;audit[i]['utf8_bytes']+=nb;audit[i]['old_scored_tokens']+=len(pos);audit[i]['whole_session_scored_tokens']+=int(mask.sum()); audit[i]['different_arg_ids']+=int(not np.array_equal(arr[pos],full[mask]));end=np.searchsorted(np.maximum(off[:,1]-1,off[:,0]),c[1]);assert end>=qual
                    audit[i]['different_tail_ids']+=int(not np.array_equal(arr[1:n],full[end-qual:end])); audit[i]['padding_slots']+=96-n
                    assert nb==len(text[a:b].encode())
                if sum(cnt[i].values())==60 or cnt[i][k]==3: break
            if all(sum(x.values())==60 for x in cnt):break
        old.update(cnt[0]);old.update(cnt[1])
    assert [c['utf8_bytes'] for c in audit]==[7071,6822]; S.R.save(out,dict(A=audit[0],B=audit[1],training=train))
if __name__=='__main__':main(Path(sys.argv[1]))
