"""CPU diagnostic, not part of a submission. Read the training split only."""
import argparse
import collections
import gzip
import hashlib
import itertools
import json
import random
import re
import statistics

import numpy as np
from tokenizers import Tokenizer


def byte_lengths(tokfile):
    data = json.load(open(tokfile))
    # Each character of this vocabulary is a byte-level BPE symbol.
    return {**{idx: len(s) for s, idx in data['model']['vocab'].items()},
            **{s['id']: len(s['content'].encode()) for s in data['added_tokens']}}


def run(train, tokenizer, divisor, seed, k):
    lens = np.diff(np.load(f'{train}/offsets.npy'), axis=1).ravel()
    median = np.median(lens)
    groups = collections.defaultdict(list)
    pattern = re.compile(rb'"instance_id"\s*:\s*("(?:[^"\\]|\\.)*")')
    with gzip.open(f'{train}/traces.jsonl.gz', 'rb') as stream:
        for i, line in enumerate(stream):
            m = pattern.search(line[:8192]); key = json.loads(m[1]) if m else json.loads(line)['instance_id']
            if not key or int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8, person=f'sr52-{seed}'.encode()).digest(),'little') % divisor:
                continue
            doc = json.loads(line)
            assert key == doc['instance_id']
            args = [(a['name'], a['arguments']) for msg in doc['messages'] if msg['role']=='assistant' for a in (msg.get('tool_calls') or [])]
            groups[key].append((doc['resolved'], -abs(lens[i]-median), -i, doc['repo_key'], args))
    assert i+1 == len(lens)
    tok = Tokenizer.from_file(tokenizer)
    sizes = byte_lengths(tokenizer)
    groups = {key: sorted(vals, reverse=True) for key, vals in groups.items()}
    prim_idx = {}; repo_keys = collections.defaultdict(list)
    def encode(args):
        for (name,text),e in zip(args,tok.encode_batch([s for _,s in args], add_special_tokens=False)):
            ids = e.ids
            assert sum(sizes[z] for z in ids) == len(text.encode())
            yield name,ids
    for key, vals in groups.items():
        doc=vals[0]; repo_keys[doc[3]].append(key)
        prim_idx[key] = {tuple(seq[j:j+k]) for _, seq in encode(doc[4]) for j in range(len(seq)-k+1)}
    rng = random.Random(seed)
    stats = collections.defaultdict(lambda: np.zeros(4,dtype=np.int64)); nlens=[]; nmatched=0; ncompar=0; pertask=[]
    for key, docs in sorted(groups.items()):
        if len(docs)<2: continue
        peers = [p for p in repo_keys[docs[0][3]] if p != key]; nmatched += bool(peers); ncompar +=1
        other = rng.choice(peers or [p for p in groups if p!=key]); tasksum=np.zeros(4,dtype=np.int64)
        for doc in docs[1:]:
            args=doc[4]; nlens.append(len(args))
            for j,(name, seq) in enumerate(encode(args)):
                out=np.zeros(4,dtype=np.int64); out[0]=sum(sizes[z] for z in seq)
                for end in range(k,len(seq)+1):
                    gram=tuple(seq[end-k:end]); w=sizes[seq[end-1]]; out[1]+=w
                    out[2]+=w*(gram not in prim_idx[key]); out[3]+=w*(gram not in prim_idx[other])
                for cat in ['all',f'resolved:{doc[0]}',f'half:{int(2*j >= len(args))}',f'tool:{name}']:
                    stats[cat]+=out
                tasksum+=out
        pertask.append(tasksum)
    print(f'sampled groups={len(groups)}, primary+secondary docs={sum(map(len,groups.values()))}, multi-task groups={ncompar}, same-repo comparators={nmatched}, secondary docs={len(nlens)}')
    print('label,argument_bytes,eligible_bytes,same_task_novel_endpoint_bytes,other_task_novel_endpoint_bytes')
    for cat,row in sorted(stats.items()): print(cat,*row,sep=',')
    s=np.array(pertask); assert np.array_equal(s.sum(axis=0),stats['all'])
    gen=np.random.default_rng(seed); draws=np.array([s[gen.integers(len(s),size=len(s))].sum(axis=0) for _ in range(1000)])
    for i in (2,3): print('task-bootstrap percentile CI, novel endpoint mass',i,np.quantile(draws[:,i]/draws[:,1],[.025,.975]))


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--train', default='/data/train'); ap.add_argument('--tokenizer',default='/data/tokenizer/tokenizer.json'); ap.add_argument('--divisor',type=int,default=32); ap.add_argument('--seed',type=int,default=0); ap.add_argument('-k',type=int,default=16); run(**vars(ap.parse_args()))
