"""Exact sampling error of two-window validation on a fixed TRAIN-only unigram loss surface."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ink12-exact-split-stage'/'recipe'))
import train


def moments(bits,counts):
    out=[]
    good=counts>0
    b,w=bits[good],counts[good]
    for prob in (np.full(len(w),1/max(1,len(w))), w/max(1,w.sum())):
        if not len(w):out.append(0.);continue
        est=b/prob
        assert np.isclose(prob@est,bits.sum())
        out.append(float(prob@((est-bits.sum())**2)))
    return out


def main():
    src,offs=train.load_source_tokens('/data/train'); dec=train.SourceDecoder('/data/tokenizer/tokenizer.json')
    group=np.sort(np.random.default_rng(4906).choice(len(offs),128,replace=False));panel=np.sort(np.random.default_rng(4917).choice(group,48,replace=False))
    train_offs=np.delete(offs,group,axis=0)
    tok=train.fit_copy_tokenizer(src,train_offs,dec,target_vocab=32768,fit_docs=2800,seed=0,slice_toks=4096,system_macro=True)
    def doc(bounds):
        txt,b,e=dec.decode_body(src,*map(int,bounds)); return np.array(([tok.bos_id] if b else [])+tok.encode(txt)+([tok.eos_id] if e else []),dtype=np.uint16),e
    freq=np.full(tok.vocab_size,.5); subset=np.random.default_rng(4923).choice(len(train_offs),64,replace=False)
    for i in subset:
        ids,_=doc(train_offs[i]);freq+=np.bincount(ids,minlength=len(freq))
    losses=-np.log2(freq/freq.sum());tag=train.ToolArgsTokenTagger(tok);assert tag.enabled
    exact=exact_bytes=early=early_bytes=targets=0; variance=np.zeros(2); windows=0; baseline_windows=0; max_choices=0; informative=0
    for i in panel:
        ids,e=doc(offs[i]);cats=tag.tag_session_slice(ids[:-1] if e else ids,0,len(ids));mask=(cats==6)|(cats==7);assert not mask[0]
        chunks=np.r_[0,np.arange(32768,len(ids),16384),len(ids)]
        bits=[];counts=[]
        for a,b in zip(chunks,chunks[1:]):
            ys=ids[a:b][mask[a:b]];bits.append(losses[ys].sum());counts.append(np.asarray(tok.pb_lens)[ys].astype(np.int64).sum())
        bits=np.array(bits);counts=np.array(counts)
        exact+=bits.sum();exact_bytes+=counts.sum();early+=bits[:2].sum();early_bytes+=counts[:2].sum();targets+=int(mask.sum());variance+=moments(bits[1:],counts[1:])
        choices=np.count_nonzero(counts[1:]);max_choices=max(max_choices,choices);informative+=int(choices>1);windows+=int(counts[0]>0)+int(choices>0);baseline_windows+=np.count_nonzero(counts[:2])
    assert targets==247565 and early_bytes==678683
    result=dict(exhaustive_proxy_bpb=exact/exact_bytes,early_two_proxy_bpb=early/early_bytes,early_two_error=early/early_bytes-exact/exact_bytes,
                uniform_tail_rmse=float(np.sqrt(variance[0])/exact_bytes),byte_proportional_tail_rmse=float(np.sqrt(variance[1])/exact_bytes),
                exhaustive_bytes=int(exact_bytes),early_bytes=int(early_bytes),sample_windows=windows,early_windows=baseline_windows,sessions=len(panel),sessions_with_multiple_later_choices=informative,max_tail_choices=int(max_choices),
                scope='TRAIN unigram fit on 64 disjoint sessions; exact per-session independent tail selection variance, fixed full-panel tagged-token byte denominator. No GPU timings, neural losses, or dev data.')
    print(json.dumps({k:(v.item() if isinstance(v,np.generic) else v) for k,v in result.items()},indent=2),flush=True)


if __name__=='__main__':main()
