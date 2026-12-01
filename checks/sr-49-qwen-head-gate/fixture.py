"""Build an ephemeral repository-disjoint TRAIN fixture for the paired architecture probe."""
import gzip, json, sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]); root.mkdir(); fit=root/'fit'; (fit/'train').mkdir(parents=True); (root/'panel').mkdir()
(fit/'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
src=Path('/data/train'); off=np.load(src/'offsets.npy',allow_pickle=False); tokens=np.memmap(src/'tokens.bin',dtype=np.uint32,mode='r'); groups={}
sys.path.insert(0,'/task'); from nanotb import score
with gzip.open(src/'sessions.jsonl.gz','rt') as f:
    for i,line in enumerate(f):
        if i>=512:break
        d=json.loads(line); r=d.get('repo_key') or d.get('repo'); text=d['text']
        if not r or not (1024<=off[i,1]-off[i,0]<=24000):continue
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
        if score.span_bytes(text,spans)>=128:groups.setdefault(r,[]).append(i)
rng=np.random.default_rng(49073); order=rng.permutation(sorted(groups)); assert len(order)>=64
hold=[int(rng.choice(groups[r])) for r in order[:32]]; train=[int(rng.choice(groups[r])) for r in order[32:160]]; assert not set(hold)&set(train)
width=int(sys.argv[2]) if len(sys.argv)>2 else None
if width is not None: assert width>=256
idx=[]; p=0
with (fit/'train/tokens.bin').open('xb') as f:
    for i in train:
        lo,hi=off[i]
        if width is not None and hi-lo>width:
            lo=int(rng.integers(lo,hi-width+1)); hi=lo+width
        tokens[lo:hi].tofile(f); idx.append((p,p+hi-lo));p+=hi-lo
np.save(fit/'train/offsets.npy',np.array(idx)); np.save(root/'panel/eval_ids.npy',hold); print('fit/hold repos',len(train),len(hold),'fit source tokens',p)
