"""Choose a fresh confirmation panel for the existing train-only CPU checkpoints."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from train import AsyncMetadataScanner


def key(x):
    return hashlib.blake2b(str(x).encode(), digest_size=16, person=b'sr52-confirm-v2').digest()


def panel(root,fixture,out):
    off=np.load(root/'train/offsets.npy',mmap_mode='r'); meta,_,err=AsyncMetadataScanner(str(root/'train'),len(off),timeout_s=300).join()
    assert meta is not None,err
    resolved,repos,tasks=meta
    with gzip.open(fixture/'train/sessions.jsonl.gz','rt') as f: rows=[json.loads(line) for line in f]
    old=np.load(fixture/'eval_ids.npy'); exclude_repo={x['repo_key'] for x in rows}|{repos[i] for i in old}; exclude_task={x['instance_id'] for x in rows}|{tasks[i] for i in old}
    by_repo=defaultdict(list)
    for i,(r,t,ok) in enumerate(zip(repos,tasks,resolved)):
        if ok==1 and r and t and r not in exclude_repo and t not in exclude_task: by_repo[r].append(i)
    chosen=[min(by_repo[r],key=key) for r in sorted(by_repo,key=key)[:48]]
    assert len({repos[i] for i in chosen})==len(chosen)==48
    assert not ({repos[i] for i in chosen}&exclude_repo or {tasks[i] for i in chosen}&exclude_task)
    out.mkdir(exist_ok=False);np.save(out/'eval_ids.npy',chosen)
    print('excluded fit+old repos/tasks',len(exclude_repo),len(exclude_task),'new repos/tasks',len(chosen),len({tasks[i] for i in chosen}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('fixture',type=Path);p.add_argument('out',type=Path);panel(**vars(p.parse_args()))
