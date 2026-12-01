"""Compare RenderCopy ranks for the exact same TRAIN target under four judge plans."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'sr-45-field-recency'))
from audit import SourceDecoder, bpb, fit_copy_tokenizer, old, score

CAPS = (256, 1024, 4096, 32768)
LABELS = ('inactive', 'no_candidate', 'miss', 'hit_first_six', 'hit_last_six')


def classify(ids, mask, tok, cap, retriever=old):
    state = np.full(len(ids), -1, dtype=np.int8)
    pruned = 0
    keys = tok.special_tokens
    for lo, hi, start, pre in bpb.plan(len(ids), cap-1, tok.bos_id, ids[0]):
        j = np.flatnonzero(mask[start:hi]) + start
        if not len(j):
            continue
        x = np.asarray(([tok.bos_id] if pre else []) + ids[lo:hi])
        q = j-lo-1+int(pre)
        assert min(q) >= 0 and (state[j] == -1).all()
        pos = np.arange(1, len(x)+1)
        opened = np.maximum.accumulate(np.where(x == keys['<tool_call>'], pos, 0))
        closed = np.maximum.accumulate(np.where(np.isin(x, [keys['</tool_call>'], keys['<|eot_id|>'], tok.eos_id]), pos, 0))
        state[j] = opened[q] > closed[q]
        p, c, f = retriever.candidates(x, tok)
        target = p+lo+1-int(pre)
        sel = np.isin(target, j)
        t = target[sel]
        assert (state[t] == 1).all() and len(np.unique(t)) == len(t)
        valid = f[sel,:,0] != 0
        assert valid.any(1).all()
        hit = valid & (x[p[sel]+1,None] == c[sel])
        state[t] = np.where(hit[:,:6].any(1), 3, np.where(hit.any(1), 4, 2))
        pruned += int(valid[:,6:].any(1).sum())
    assert np.array_equal(state >= 0, mask)
    return state[mask], pruned


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    src = Path('/data'); off = np.load(src/'train/offsets.npy'); t = np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec = SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    lengths = off[:,1]-off[:,0]; docs = np.random.default_rng(379).choice(np.flatnonzero((lengths>=2048)&(lengths<=8192)),64,replace=False)
    tok = fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=379,exclude_src_set=set(docs),slice_toks=2048)
    counts = {k:np.zeros(5,dtype=int) for k in CAPS}; pruned = dict.fromkeys(CAPS,0); model_lengths = []
    pairs = {key:np.zeros((5,5), dtype=int) for key in itertools.combinations(CAPS,2)}
    for i in docs:
        txt = dec.decode_body(t,*map(int,off[i]))[0]; ids = tok.encode(txt); model_lengths.append(len(ids)); assert tok.decode(ids) == txt
        spans = score.tool_args_spans(txt,score.tool_call_spans(txt,score.assistant_spans(txt))); mask = score.model_output_mask(txt,np.asarray(tok.token_offsets(txt)),spans)
        states = {}
        for k in CAPS:
            states[k], n = classify(ids,mask,tok,k); pruned[k] += n; counts[k] += np.bincount(states[k],minlength=5)
        for (j,k), matrix in pairs.items():
            np.add.at(matrix,(states[j],states[k]),1)
    v = counts[4096]; assert (sum(v),sum(v[2:]),pruned[4096],sum(v[3:]),v[4]) == (55044,50035,4936,38935,110)
    res = dict(seed=379,docs=len(docs),model_length_range=[min(model_lengths),max(model_lengths)],labels=LABELS,counts={k:v.tolist() for k,v in counts.items()},pruned=pruned,earlier_rows_later_columns={f'{j}-{k}':v.tolist() for (j,k),v in pairs.items()})
    with a.report.open('x') as f: json.dump(res,f,indent=2); f.write('\n')
    print(res)


if __name__ == '__main__': main()
