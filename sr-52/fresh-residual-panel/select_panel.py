"""Select unseen TRAIN repositories and tasks; keep session IDs local."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def key(x):
    return hashlib.blake2b(str(x).encode(),digest_size=16,person=b'sr52-confirm-v3').digest()


def run(scanner,fit,previous,out):
    sys.path.insert(0,str(scanner));from train import AsyncMetadataScanner
    root=Path('/data/train');off=np.load(root/'offsets.npy',mmap_mode='r');meta,_,err=AsyncMetadataScanner(str(root),len(off),timeout_s=300).join();assert meta is not None,err
    ok,repos,tasks=meta
    with gzip.open(fit/'train/sessions.jsonl.gz','rt') as f: rows=[json.loads(s) for s in f]
    old=np.concatenate([np.load(p/'eval_ids.npy') for p in (fit,previous)])
    er={r['repo_key'] for r in rows}|{repos[i] for i in old};et={r['instance_id'] for r in rows}|{tasks[i] for i in old}
    by_repo=defaultdict(list)
    for i,(r,t,v) in enumerate(zip(repos,tasks,ok)):
        if v==1 and r and t and r not in er and t not in et:by_repo[r].append(i)
    used=set();chosen=[]
    for r in sorted(by_repo,key=key):
        i=next((j for j in sorted(by_repo[r],key=key) if tasks[j] not in used),None)
        if i is not None: chosen.append(i);used.add(tasks[i])
        if len(chosen)==48:break
    assert len({repos[i] for i in chosen})==len(used)==48 and not used&et and not {repos[i] for i in chosen}&er
    out.mkdir();np.save(out/'eval_ids.npy',chosen);print('excluded repos/tasks',len(er),len(et),'selected',len(chosen),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('scanner','fit','previous','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
