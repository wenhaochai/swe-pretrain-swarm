"""Train-only measurement of normalized loss mass in verified, contiguous packed windows."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, assistant_spans, decode_offsets, model_output_mask, tool_args_spans, tool_call_spans


def summarize(mask, width, blocks):
    xs = mask.reshape(-1,width)[:,1:]
    counts = xs.sum(axis=1)
    p = counts/(width-1)
    def weight_mass(frac):
        return 1.5*frac/(1+0.5*frac)
    # Compare normalization per window with common group denominators. The
    # latter uses contiguous groups, not the production loader's permutation.
    pg = p.reshape(-1,blocks).mean(axis=1)
    return dict(width=width,windows=len(p),mixed=int(((p>0)&(p<1)).sum()),
                uniform=p.mean(),per_window=weight_mass(p).mean(),group_size=blocks,
                per_group=weight_mass(pg).mean(),p10_p50_p90=np.quantile(p,[.1,.5,.9]).tolist())


def packed_prefix(size):
    codec = Codec(); tok = codec.tok
    bos,eos = (tok.token_to_id(s) for s in ('<|begin_of_text|>','<|end_of_text|>'))
    offsets = np.load('/data/train/offsets.npy',mmap_mode='r')
    stream = np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
    parts=[]; total=0; repos=set(); sessions=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line,(lo,hi) in zip(f,offsets):
            row = json.loads(line); text = row['text']; ids = tok.encode(text,add_special_tokens=False).ids
            off = decode_offsets(codec,ids,text); assert off is not None
            mask = model_output_mask(text,off,tool_args_spans(text,tool_call_spans(text,assistant_spans(text))))
            prepend = not ids or ids[0]!=bos
            expected = ([bos] if prepend else []) + ids + [eos]
            assert lo==total and np.array_equal(expected,stream[lo:hi]), 'packed session alignment mismatch'
            parts.append(np.r_[np.zeros(int(prepend),dtype=bool),mask,False]); total=int(hi)
            sessions+=1;repos.add(row.get('repo_key') or row.get('repo'))
            if total>=size:
                break
    assert total>=size
    return np.concatenate(parts)[:size],offsets[:sessions,0],len(repos)


def main():
    size=128*32768; mask,starts,repos=packed_prefix(size)
    print(json.dumps(dict(tokens=size,sessions=len(starts),repos=repos)),flush=True)
    for width in (128,4096,32768):
        print(json.dumps(summarize(mask,width,16)),flush=True)


if __name__=='__main__':
    main()
