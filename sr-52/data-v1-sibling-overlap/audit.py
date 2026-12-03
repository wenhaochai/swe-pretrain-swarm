"""Do not persist any argument text. Compare exact UTF-8 payloads on TRAIN only."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.append('/task')
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes


def overlap(seq, other):
    return sum(len(s) for s in seq if s in other)


def summarize(pairs, payloads):
    totals = dict(pairs=len(pairs), nonempty=0, calls=0, arg_bytes=0, paired=0, shifted=0, within=0)
    rates = []
    for i,(a,b) in enumerate(pairs):
        seq = payloads[b]; denom=sum(map(len,seq)); numerator=overlap(seq,set(payloads[a]))
        totals['arg_bytes'] += denom; totals['calls'] += len(seq)
        totals['paired'] += numerator
        totals['shifted'] += overlap(seq,set(payloads[pairs[(i+1)%len(pairs)][0]]))
        totals['within'] += denom-sum(map(len,set(seq)))
        if denom:
            rates.append(numerator/denom)
    totals['nonempty']=len(rates)
    totals['median_task_overlap']=float(np.median(rates)) if rates else None
    return totals


def run():
    base=Path('/data/train'); lens=np.diff(np.load(base/'offsets.npy',allow_pickle=False),axis=1).ravel(); med=int(np.median(lens))
    groups=defaultdict(list); flags=[]; fn=base/'sessions.jsonl.gz'
    with gzip.open(fn,'rb') as f:
        for i,line in enumerate(f):
            # Read the metadata object without decoding the large rendered session where possible.
            hdr, sep, _ = line.partition(b', "text":'); row=json.loads(hdr+b'}' if sep else line)
            repo=row.get('repo_key') or row.get('repo'); inst=row.get('instance_id'); flags.append(row.get('resolved')==1)
            if repo and inst: groups[repo,inst].append(i)
    assert len(flags)==len(lens)
    by_repo=defaultdict(list)
    for (repo,inst),ids in groups.items():
        if len(ids)>=2: by_repo[repo].append(ids)
    rng=np.random.default_rng(5217); repos=sorted(by_repo); rng.shuffle(repos)
    pairs=[]; expected={}
    for repo in repos[:128]:
        candidates=by_repo[repo]; ids=candidates[rng.integers(len(candidates))]
        a=max(ids,key=lambda i:(flags[i],-abs(int(lens[i])-med),-i)); b=int(rng.choice([i for i in ids if i!=a]))
        pairs.append((a,b)); expected[a]=expected[b]=repo
    payloads={}; seen_inst={}
    with gzip.open(fn,'rb') as f:
        for i,line in enumerate(f):
            if i not in expected: continue
            row=json.loads(line); text=row['text']; seen_inst[i]=row['instance_id']; assert (row.get('repo_key') or row.get('repo'))==expected[i]
            spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
            payloads[i]=[text[a:b].encode('utf8') for a,b in spans]; assert sum(map(len,payloads[i]))==span_bytes(text,spans)
            if len(payloads)==len(expected):break
    assert len(seen_inst)==2*len(pairs) and all(seen_inst[a]==seen_inst[b] for a,b in pairs)
    for p in (0,1):print(json.dumps(dict(panel=p,eligible_repos=len(repos),**summarize(pairs[p::2],payloads))),flush=True)


if __name__=='__main__':
    run()
