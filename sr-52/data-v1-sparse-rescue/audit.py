"""Audit sparse-window rescue using the reference's tagger, packer and aligned targets."""
import collections
import importlib.util
import json
from pathlib import Path

import numpy as np

ref = Path(__file__).resolve().parents[1] / 'data-v1-control15/recipe/train.py'
spec = importlib.util.spec_from_file_location('reference_train', ref)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def measure(ids, cats, seg, T, tok):
    row, roles, elig = r.assemble_and_tag_bin_fast(ids, cats, [seg], T, tok.bos_id, tok.eos_id)
    target, c, valid = r.build_dense_targets(row[None], roles[None], elig[None], tok.eos_id)
    arg = valid & ((c == 6) | (c == 7))
    return int(valid.sum()), int(arg.sum()), int(tok.pb_lens[target[arg]].sum())


def run():
    toks, offs = r.load_source_tokens('/data/train')
    dec = r.SourceDecoder('/data/tokenizer/tokenizer.json')
    sample = np.random.default_rng(5203).permutation(len(offs))[:288]
    fits, *panels = np.split(sample, [96,192])
    tok = r.fit_copy_tokenizer(toks, offs[fits], dec, 8192, 96, 52, max_mb=4.)
    tag = r.ToolArgsTokenTagger(tok); assert tag.enabled
    for p, docs in enumerate(panels):
        stats = collections.defaultdict(collections.Counter)
        for ix in docs:
            text, bos, eos = dec.decode_body(toks, *map(int,offs[ix]))
            ids = np.r_[[tok.bos_id]*int(bos), tok.encode_to_numpy(text), [tok.eos_id]*int(eos)].astype(np.int64)
            n = len(ids); assert n and np.any(ids==tag.sh_id)
            cats = tag.tag_session_slice(ids[:n-int(eos)],0,n)
            bounds = np.array([[0,n]])
            _, hv, _, _, _ = r.compute_prompt_hashes_and_shards(ids,bounds,tag,1,0)
            for T in (16384,32768):
                def segment(hashval):
                    bins = r.build_eval_aligned_bins(bounds,T,sess_hashes=hashval)
                    assert len(bins)==len(bins[0])==1
                    seg=bins[0][0]; assert seg[2]-seg[1]==min(T,n)
                    return seg
                base=segment(hv); a=measure(ids,cats,base,T,tok); b=a
                sparse = n>T and a[1]*100<a[0]
                if sparse:
                    stride=T//2; count=(n-T+stride-1)//stride+1
                    w=(int(hv[0]) & 0x7fffffff)%count
                    alt=segment([(w+count//2)%count]); assert alt!=base
                    b=measure(ids,cats,alt,T,tok)
                better = sparse and b[1]*a[0]>a[1]*b[0]
                for name,m,change in [('stock',a,False),('blind',b,sparse),('rescue',b if better else a,better)]:
                    st=stats[T,name]; st.update(docs=1,long=int(n>T),changed=int(change),valid=m[0],args=m[1],arg_bytes=m[2],arg_docs=int(m[1]>0))
        for (T,name), st in stats.items():
            print(json.dumps(dict(panel=p,T=T,arm=name,**st)),flush=True)


if __name__=='__main__':
    run()
