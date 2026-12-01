"""Local-only pair fixture: change fitting repositories, keep the evaluation panel fixed."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('out',type=Path); p.add_argument('panel',type=Path); a=p.parse_args()
held_ids=set(np.load(a.panel/'eval_ids.npy').tolist()); assert len(held_ids)==24 and min(held_ids)>=1024
old=set(); chosen=[]; keys=set(); held=set()
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for i,line in enumerate(f):
        key=json.loads(line).get('repo_key')
        if i<192: old.add(key)
        elif i<1024 and key and key not in old and len(chosen)<192:
            chosen.append(i); keys.add(key)
        if i in held_ids: held.add(key)
        if i==max(held_ids): break
assert len(chosen)==192 and len(held)==24 and not (keys & old or keys & held or old & held)
src=Path('/data/train'); offsets=np.load(src/'offsets.npy'); ids=np.memmap(src/'tokens.bin',mode='r',dtype='uint32')
a.out.mkdir(); tr=a.out/'train'; tr.mkdir(); (a.out/'tokenizer').symlink_to('/data/tokenizer',target_is_directory=True)
rows=[]; pos=0
with (tr/'tokens.bin').open('xb') as f:
    for lo,hi in offsets[chosen]:
        tail=ids[max(lo,hi-4096):hi]; tail.tofile(f); rows.append((pos,pos+len(tail))); pos+=len(tail)
np.save(tr/'offsets.npy',np.array(rows,dtype=np.int64))
print(json.dumps(dict(sessions=len(chosen),distinct_fit_repos=len(keys),source_tokens=pos,overlap_with_old_fit=0,overlap_with_panel=0)))
