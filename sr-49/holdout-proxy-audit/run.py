"""Compare two-window holdout target inclusion to official spans on TRAIN, no logits."""
import collections
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
sys.path.insert(0,'/task')
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
from nanotb.appl import decode_offsets

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ink12-exact-split-stage'/'recipe'))
import train


def proxy_window(n,t=32768):
    valid=np.zeros(n,bool)
    pos=prev_end=0
    for _ in range(2):
        end=min(n,pos+t); first=max(1,prev_end-pos)
        valid[pos+first:end]=True
        if end==n:break
        prev_end=end;pos+=t//2
    return valid


def main():
    src,offs=train.load_source_tokens('/data/train'); dec=train.SourceDecoder('/data/tokenizer/tokenizer.json')
    group=np.sort(np.random.default_rng(4906).choice(len(offs),128,replace=False))
    panel=np.sort(np.random.default_rng(4917).choice(group,48,replace=False))
    tok=train.fit_copy_tokenizer(src,np.delete(offs,group,axis=0),dec,target_vocab=32768,fit_docs=2800,seed=0,slice_toks=4096,system_macro=True)
    tag=train.ToolArgsTokenTagger(tok); assert tag.enabled; mdl=SimpleNamespace(detokenize=tok.decode)
    counts=collections.Counter(); shares=[]
    for row in panel:
        txt,b,e=dec.decode_body(src,*map(int,offs[row])); ids=([tok.bos_id] if b else [])+tok.encode(txt)+([tok.eos_id] if e else [])
        text=('<|begin_of_text|>' if b else '')+txt+('<|end_of_text|>' if e else '')
        assert ids==tok.encode(text) and tok.decode(ids)==text
        off=decode_offsets(mdl,ids,text); assert off is not None
        asst=assistant_spans(text); calls=tool_call_spans(text,asst); spans=tool_args_spans(text,calls)
        official=model_output_mask(text,off,asst)&model_output_mask(text,off,calls)&model_output_mask(text,off,spans)
        assert not official[0]
        ids=np.asarray(ids,dtype=np.uint16); cats=tag.tag_session_slice(ids[:-1] if e else ids,0,len(ids));tags=(cats==6)|(cats==7)
        window=proxy_window(len(ids));weights=np.asarray(tok.pb_lens)[ids]; missed=int((official&~window).sum()); inwin=official&window
        matched=int((inwin&tags).sum()); extra=int((window&tags&~official).sum()); missing=int((inwin&~tags).sum())
        counts.update(sessions=1,official_calls=len(spans),tokens=len(ids),official_tokens=int(official.sum()),official_bytes=span_bytes(text,spans),
                      official_whole_token_bytes=int(weights[official].sum()),omitted_official_tokens_by_window=missed,sessions_with_omission=int(missed>0),
                      both_tokens_in_window=matched,official_only_in_window=missing,proxy_only_in_window=extra,
                      proxy_whole_token_bytes_in_window=int(weights[window&tags].sum()),official_whole_token_bytes_in_window=int(weights[inwin].sum()))
        if official.any():shares.append(float(inwin.sum()/official.sum()))
    assert counts['official_tokens']==counts['omitted_official_tokens_by_window']+counts['both_tokens_in_window']+counts['official_only_in_window']
    print(json.dumps(dict(counts=dict(counts),arg_sessions=len(shares),mean_session_retention=float(np.mean(shares)),scope='Uniform 48-session subset of train-only panel; not the job-specific selected holdout. Two T32768 windows stride 16384. No likelihood or predicted BPB.'),indent=2),flush=True)


if __name__=='__main__':main()
