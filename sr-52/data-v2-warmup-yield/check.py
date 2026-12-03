"""Compare eligibility only: same TRAIN sessions, starts, token IDs and target shift."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import train as tr


def measure(ids,cats,seg,T,tok):
    row,roles,elig=tr.assemble_and_tag_bin_fast(ids,cats,[seg],T,tok.bos_id,tok.eos_id)
    y,c,v=tr.build_dense_targets(row[None],roles[None],elig[None],tok.eos_id)
    return y,c,v


def run():
    toks,off=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    ix=np.random.default_rng(5245).permutation(len(off))[:288];fit,p0,p1=np.split(ix,[96,192]);tok=tr.fit_copy_tokenizer(toks,off[fit],dec,8192,96,52,max_mb=4.);tag=tr.ToolArgsTokenTagger(tok);assert tag.enabled
    for p,panel in enumerate((p0,p1)):
        counts=defaultdict(Counter)
        for i in panel:
            text,bos,eos=dec.decode_body(toks,*map(int,off[i]));ids=np.concatenate(([tok.bos_id]*int(bos),tok.encode_to_numpy(text),[tok.eos_id]*int(eos))).astype(np.int64);n=len(ids);bounds=np.array([[0,n]]);cats=tag.tag_session_slice(ids[:n-int(eos)],0,n);_,hv,_,_,_=tr.compute_prompt_hashes_and_shards(ids,bounds,tag,1,0)
            for T in (16384,32768):
                bins=tr.build_eval_aligned_bins(bounds,T,sess_hashes=hv);assert len(bins)==len(bins[0])==1
                seg=bins[0][0];base=measure(ids,cats,seg,T,tok);cand=measure(ids,cats,(*seg[:3],min(seg[3],T//8)),T,tok)
                y,c,v=base;z,d,w=cand;assert np.array_equal(y,z) and np.array_equal(c[v],d[v]) and np.all(w[v]);new=w&~v;idx=np.flatnonzero(new);assert not len(idx) or (seg[1]>0 and min(idx)+1>=T//8)
                av=v&np.isin(c,(6,7));extra=new&np.isin(d,(6,7));counts[T].update(docs=1,changed=int(new.any()),valid=int(v.sum()),new_valid=int(new.sum()),args=int(av.sum()),new_args=int(extra.sum()),bytes=int(tok.pb_lens[y[av]].sum()),new_bytes=int(tok.pb_lens[y[extra]].sum()))
        for T,k in counts.items():
            gain=k['new_bytes']/k['bytes'];print(json.dumps(dict(panel=p,T=T,**k,arg_byte_gain=gain,marginal_arg_density=k['new_args']/max(1,k['new_valid']),passed=gain>=.03)),flush=True)


if __name__=='__main__':run()
