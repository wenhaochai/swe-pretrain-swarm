"""Audit TRAIN-only category-7 canonical bigram witnesses in actual rotating crops.

python -IB run.py; output aggregates only. Not a measure of copying probability or BPB.
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'ink18-system-macro-60m'/'recipe'))
import train


def previous_starts(canon):
    # For the bigram ending at token j, store the START of its nearest earlier match.
    keys = (canon[:-1].astype(np.int64) << 16) | canon[1:]
    order = np.argsort(keys, kind='stable')
    prev = np.full(len(canon), -1, dtype=np.int64)
    pairs = keys[order[1:]] == keys[order[:-1]]
    prev[1 + order[1:][pairs]] = order[:-1][pairs]
    return prev


def main():
    rng = np.random.default_rng(132)
    for n in (1, 2, 63, 257):
        ids = rng.integers(0, 4, n)
        brute = [-1] + [max((i for i in range(j-1) if tuple(ids[i:i+2]) == tuple(ids[j-1:j+1])), default=-1) for j in range(1,n)]
        assert np.array_equal(previous_starts(ids), brute)
    source, offs = train.load_source_tokens('/data/train')
    dec = train.SourceDecoder('/data/tokenizer/tokenizer.json')
    held = np.sort(np.random.default_rng(4906).choice(len(offs), 128, replace=False))
    tok = train.fit_copy_tokenizer(source, np.delete(offs, held, axis=0), dec, target_vocab=32768,
                                   fit_docs=2800, seed=0, system_macro=True)
    tagger = train.ToolArgsTokenTagger(tok); assert tagger.enabled
    totals = {}; tokens = 0
    for i in held:
        lo, hi = map(int,offs[i]); text,bos,eos = dec.decode_body(source,lo,hi)
        ids = np.asarray(([tok.bos_id] if bos else [])+tok.encode(text)+([tok.eos_id] if eos else []), dtype=np.uint16)
        tokens += len(ids)
        cats = tagger.tag_session_slice(ids[:-1] if eos else ids, 0, len(ids))
        prev = previous_starts(tagger.canon_lut[ids]); args = (cats == 6) | (cats == 7)
        assert np.array_equal(prev[args] >= 0, cats[args] == 7)
        bounds = np.array([[0,len(ids)]]); _,hashes,*_ = train.compute_prompt_hashes_and_shards(ids,bounds,tagger,1,1000)
        for T in (16384,32768):
            for epoch in (0,1):
                [[(_,a,b,sf)]] = train.build_eval_aligned_bins(bounds,T,sess_hashes=hashes,ctx_warmup=128,epoch=epoch)
                valid = np.arange(a+max(1,sf), b)
                valid = valid[(ids[valid-1]!=tok.eos_id) & (ids[valid]!=tok.eos_id)]
                targets=valid[args[valid]]; copied=targets[cats[targets]==7]; lost=int((prev[copied]<a).sum())
                assert a>0 or lost==0
                row = totals.setdefault(f'T{T}/epoch{epoch}', dict(sessions=0,cropped_left=0,arg_targets=0,session_copy=0,no_in_crop_witness=0,sessions_with_loss=0))
                for k,v in zip(row,(1,a>0,len(targets),len(copied),lost,lost>0)): row[k]+=int(v)
    ref=json.loads((HERE.parent/'ink18-system-macro-60m'/'coverage_32k_train_only.json').read_text()); assert tokens==ref['macro_on']
    for row in totals.values(): row['lost_fraction_of_copy']=row['no_in_crop_witness']/max(1,row['session_copy'])
    result=dict(sessions=len(held),macro_tokens=tokens,totals=totals,scope='Uniform session panel; one crop per session, not weighted by training session inclusion or stage exposure. Bigram match is lexical evidence, not causal attribution.')
    print(json.dumps(result,indent=2)); (HERE/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__': main()
