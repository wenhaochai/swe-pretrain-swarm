"""Build a fresh CPU-only TRAIN fixture. Never ship any files this generates."""
import gzip, itertools, json, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1]); data = Path('/data/train')
fit = out / 'fixture' / 'train'; fit.mkdir(parents=True, exist_ok=False)
(out/'fixture'/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
off = np.load(data/'offsets.npy'); src = np.memmap(data/'tokens.bin', mode='r', dtype=np.uint32)
pool = np.arange(576,len(off)); old = np.random.default_rng(5316).choice(pool,24,replace=False)
old2 = np.random.default_rng(5318).choice(np.setdiff1d(pool,old),24,replace=False)
excluded = set(old) | set(old2)
with gzip.open(data/'sessions.jsonl.gz','rb') as f:
    keys = [json.loads(line)['repo_key'] for line in itertools.islice(f,1600)]
seen = set(keys[:32]); chosen = []
for i in np.random.default_rng(5320).permutation(np.arange(576,1600)):
    k = keys[i]
    if not k or i in excluded or k in seen: continue
    seen.add(k); chosen.append(int(i))
    if len(chosen)==56: break
assert len(chosen)==len({keys[i] for i in chosen})==56
ids=chosen[:32]; wanted=set(ids); offsets=[]; pos=0
with gzip.open(data/'sessions.jsonl.gz','rb') as f:
    lines={i:line for i,line in enumerate(itertools.islice(f,max(ids)+1)) if i in wanted}
with (fit/'tokens.bin').open('xb') as dst, gzip.open(fit/'sessions.jsonl.gz','xb') as sessions:
    for i in ids:
        lo,hi=map(int,off[i]); src[lo:hi].tofile(dst); offsets.append((pos,pos+hi-lo)); pos+=hi-lo
        sessions.write(lines[i])
np.save(fit/'offsets.npy',np.asarray(offsets,dtype=np.int64)); np.save(out/'eval_ids.npy',chosen[32:])
print('Distinct fit/eval repos:',len(ids),len(chosen[32:]),'; shared:',len(set(keys[i] for i in ids)&set(keys[i] for i in chosen[32:])))
