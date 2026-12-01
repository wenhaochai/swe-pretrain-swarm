"""Same-target shortlist membership test. Only TRAIN sources, fresh tokenizer fit."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sr-45-compact-trigrams'))
from check import SourceDecoder, fit_copy_tokenizer, compact, bpb
from long_sessions import score

spec = spec_from_file_location('variant', HERE.parents[1] / 'sr-45/count-shortlist/rendercopy.py')
variant = module_from_spec(spec)
spec.loader.exec_module(variant)


def measure(ids, mask, tok):
    out = Counter()
    for lo, hi, start, pre in bpb.plan(len(ids), 32767, tok.bos_id, ids[0]):
        x = np.asarray(([tok.bos_id] if pre else []) + ids[lo:hi]); j = np.flatnonzero(mask[start:hi]) + start
        q = j - lo - 1 + int(pre)
        assert np.array_equal(x[q+1], np.asarray(ids)[j])
        p, c, f = compact.candidates(x, tok); v, d, g = variant.candidates(x, tok)
        assert np.array_equal(p, v)
        overflow = f[:,0,7] > np.float32(np.log1p(12)/3)
        assert np.array_equal(c[~overflow], d[~overflow]) and np.array_equal(f[~overflow], g[~overflow])
        changed = (c != d).any(1); assert not (changed & ~overflow).any()
        for k in np.flatnonzero(changed):
            common = np.isin(c[k], d[k]); other = np.isin(d[k], c[k]); assert np.array_equal(c[k,common], d[k,other]) and np.array_equal(f[k,common], g[k,other])
        keep = np.isin(p, q); labels = x[p[keep]+1,None]; hit = ((labels == c[keep]) & (f[keep,:,0] != 0)).any(1); alt = ((labels == d[keep]) & (g[keep,:,0] != 0)).any(1)
        out.update(targets=len(q), windows=1, candidate_targets=int(keep.sum()), overflow_targets=int(overflow[keep].sum()), changed_targets=int(changed[keep].sum()), parent=int(hit.sum()), variant=int(alt.sum()), gained=int((alt & ~hit).sum()), lost=int((hit & ~alt).sum()))
    assert out['targets'] == int(mask.sum()); return out


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--report', required=True, type=Path); a = ap.parse_args()
    ref = json.loads((HERE.parent/'sr-45-copy-depth/long_sessions.json').read_text()); src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json')); lengths=off[:,1]-off[:,0]; pool=np.flatnonzero((lengths>=32768)&(lengths<=65536)); assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048)
    totals=Counter(); docs=[]
    for doc in ref['docs']:
        text=dec.decode_body(t,*map(int,off[doc['source_id']]))[0]; ids=tok.encode(text); assert len(ids)==doc['model_length'] and tok.decode(ids)==text
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); mask=score.model_output_mask(text,np.asarray(tok.token_offsets(text)),spans); r=measure(ids,mask,tok); assert r['targets']==doc['targets']; totals.update(r); docs.append(dict(source_id=doc['source_id'],**r))
    assert (totals['parent'],totals['targets'],totals['windows'])==(80152,95384,42)
    pos=sum(d['variant']>d['parent'] for d in docs); print(dict(totals), 'positive docs',pos,flush=True)
    with a.report.open('x') as f: json.dump(dict(totals=totals,positive=pos,docs=docs),f,indent=2); f.write('\n')


if __name__=='__main__':main()
