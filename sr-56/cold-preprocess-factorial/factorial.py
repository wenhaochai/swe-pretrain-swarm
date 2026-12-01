"""Time cold preprocessing phases in fresh processes; require identical artifacts."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

p=argparse.ArgumentParser(); p.add_argument('trainer'); p.add_argument('codec'); p.add_argument('--docs',type=int,default=256); p.add_argument('--arm',type=int,choices=range(4)); a=p.parse_args()
if a.arm is None:
    groups=[[] for _ in range(4)]; expected=None
    for order in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)):
        for arm in order:
            cmd=[sys.executable,'-I',str(Path(__file__).resolve()),a.trainer,a.codec,'--docs',str(a.docs),'--arm',str(arm)]
            r=json.loads(subprocess.check_output(cmd,text=True).splitlines()[-1]); print(json.dumps(r),flush=True)
            if expected is None:expected=r['digest']
            assert r['digest']==expected
            groups[arm].append(r)
    print('medians init/pass1+fork/merge+join/total by arm:')
    for i,rs in enumerate(groups):print(i,[median(r[k] for r in rs) for k in ('init','pass1','merge','seconds')])
    sys.exit(0)

import numpy as np
sys.path.insert(0,str(Path(a.trainer).resolve()));import train
sys.path.insert(0,str(Path(__file__).resolve().parent))
ct=train.M.CopyTikTok.load(a.codec); offs=np.load('/data/train/offsets.npy'); toks=np.memmap('/data/train/tokens.bin',np.uint32,'r')
docs=np.random.default_rng(5619).choice(len(offs),a.docs,replace=False);bounds=np.linspace(0,len(docs),3,dtype=int)
with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
    tmp=Path(temp); start=perf_counter(); decoder=train.SourceDecoder; tagger=train.ToolArgsTokenTagger
    if a.arm & 1:
        from packed_decoder import PackedDecodeMixin
        class Decoder(PackedDecodeMixin,decoder):pass
        decoder=Decoder
    if a.arm & 2:
        from atomic_tagger import AtomicThinkMixin
        class Tagger(AtomicThinkMixin,tagger):pass
        tagger=Tagger
    d=decoder('/data/tokenizer/tokenizer.json'); z=tagger(ct)
    if a.arm & 1:assert d._pieces is not None
    train._FUSED_SETUP_CTX=toks,offs,d,ct,z,docs,temp
    t1=perf_counter(); pool=mp.get_context('fork').Pool(2)
    try:
        rs=pool.map(train._fused_worker_pass1,[(i,int(bounds[i]),int(bounds[i+1])) for i in range(2)]); t2=perf_counter()
        lens=[int(r[1].sum()) for r in rs]; n=sum(lens)
        for path,size in [('merged.u16',2*n),('merged_cats.u8',n)]:
            with (tmp/path).open('wb') as f:f.truncate(size)
        pool.map(train._fused_worker_merge,[(0,0,lens[0],temp),(1,lens[0],lens[1],temp)])
    finally:pool.close();pool.join()
    end=perf_counter(); dig=hashlib.sha256()
    for path in ('merged.u16','merged_cats.u8'):dig.update((tmp/path).read_bytes())
    for _,lengths,ph,sh,repos in rs:
        for arr in (lengths,ph,sh):dig.update(arr.tobytes())
        dig.update(json.dumps(repos).encode())
    print(json.dumps(dict(arm=a.arm,init=t1-start,pass1=t2-t1,merge=end-t2,seconds=end-start,tokens=n,digest=dig.hexdigest())))
