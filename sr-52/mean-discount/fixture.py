"""Make a small TRAIN-only, repository-disjoint CPU research fixture. Not a submission."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from train import AsyncMetadataScanner, load_source_tokens


def hash_key(s):
    return hashlib.blake2b(str(s).encode(),digest_size=16,person=b'sr52-fixture-v1').digest()


def make(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(exist_ok=False); (dst/'train').mkdir()
    (dst/'tokenizer').symlink_to((src/'tokenizer').resolve())
    t, off = load_source_tokens(src/'train')
    meta, _, err = AsyncMetadataScanner(str(src/'train'),len(off),timeout_s=300).join()
    assert meta is not None, err
    res, repos, insts = meta
    by_task = defaultdict(list); by_repo = defaultdict(list)
    for i,(r,k) in enumerate(zip(repos,insts)):
        if r and k: by_task[k].append(i); by_repo[r].append(i)
    reserved = sorted(by_repo,key=hash_key)[:24]
    eval_ids = [min((i for i in by_repo[r] if res[i]==1),key=lambda i: hash_key(i),default=None) for r in reserved]
    eval_ids = [i for i in eval_ids if i is not None]
    pairs = [k for k,gr in by_task.items() if len(gr)>1 and not any(repos[i] in reserved for i in gr)]
    train_ids = sorted(i for k in sorted(pairs,key=hash_key)[:72] for i in by_task[k])
    assert not ({repos[i] for i in train_ids} & {repos[i] for i in eval_ids})
    assert not ({insts[i] for i in train_ids} & {insts[i] for i in eval_ids})
    out=[]; at=0
    with open(dst/'train/tokens.bin','wb') as f,gzip.open(dst/'train/sessions.jsonl.gz','wt') as g:
        for i in train_ids:
            a,b=off[i];f.write(t[a:b].tobytes());out.append((at,at+b-a));at+=b-a
            # Only metadata is accessed by the scanner; model training uses the lossless tokens.
            g.write(json.dumps(dict(repo_key=repos[i],instance_id=insts[i],resolved=int(res[i]),text=''))+'\n')
    np.save(dst/'train/offsets.npy',out); np.save(dst/'eval_ids.npy',eval_ids)
    print(len(train_ids),'train sessions from',len({repos[i] for i in train_ids}),'repos,',len(eval_ids),'distinct confirmation repos',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('dst');make(**vars(p.parse_args()))
