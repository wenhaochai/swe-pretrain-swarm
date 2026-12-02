"""Research only: compare complete prior counting with identical retokenized TRAIN inputs."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import numpy as np
from model import CopyTikTok
import args_prior as new


def compare(parent, tokenizer, panel):
    spec=importlib.util.spec_from_file_location('ref_prior',parent); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    tok=CopyTikTok.load(str(tokenizer)); blocked=set(json.loads(panel.read_text())['repo_keys']); docs=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for line in f:
            r=json.loads(line)
            if r['repo_key'] in blocked: continue
            ids=tok.encode(r['text']); assert tok.decode(ids)==r['text']
            docs.append(np.array([*ids,tok.eos_id],np.int64))
            if len(docs)==12: break
    assert len(docs)==12
    edges=np.cumsum([0]+list(map(len,docs))); offsets=np.column_stack((edges[:-1],edges[1:])); tokens=np.concatenate(docs)
    times={k:[] for k in ('parent','candidate')}; ref=None
    for k,impl in [('parent',old),('candidate',new),('candidate',new),('parent',old)]:
        t=perf_counter(); counts=impl.count_args(tokens,offsets,range(len(docs)),tok); times[k].append(perf_counter()-t)
        if ref is None: ref=counts
        assert np.array_equal(counts,ref) and ref.sum()>0
    return dict(docs=len(docs),vocab=tok.vocab_size,tokens_with_eos=len(tokens),targets=int(ref.sum()),
                counts_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),seconds=times)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','tokenizer','panel'): parser.add_argument(key,type=Path)
    a=parser.parse_args(); print(json.dumps(compare(a.parent,a.tokenizer,a.panel),indent=2))
