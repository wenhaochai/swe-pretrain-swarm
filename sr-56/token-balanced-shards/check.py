"""CPU diagnostic only: runtime worker tasks and canonical, partition-independent digest."""
import argparse, hashlib, json, multiprocessing as mp, sys, tempfile
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); from balanced import token_bounds
p=argparse.ArgumentParser();p.add_argument('trainer');p.add_argument('codec');p.add_argument('--seed',type=int,default=56);p.add_argument('--arm',choices=('count','tokens'),required=True);p.add_argument('--docs',type=int,default=128);p.add_argument('--replay',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(a.trainer).resolve()));import train
ct=train.M.CopyTikTok.load(a.codec); offs=np.load('/data/train/offsets.npy'); toks=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(a.seed)
# Preserve natural ordering, as in the trainer. Select a contiguous crop to retain clustering.
lo=int(rng.integers(0,len(offs)-a.docs+1)); docs=np.arange(lo,lo+a.docs); lens=offs[:,1]-offs[:,0]
count=lambda n,k:np.linspace(0,n,k+1,dtype=np.int64)
def loads(lengths,b):return [int(lengths[i:j].sum()) for i,j in zip(b,b[1:])]
fullmax=[max(loads(lens,b)) for b in (count(len(lens),64),token_bounds(lens,64))]
d=train.SourceDecoder('/data/tokenizer/tokenizer.json'); z=train.ToolArgsTokenTagger(ct)
def timed(task):
    t=perf_counter(); r=train._fused_worker_pass1(task); return r,perf_counter()-t
with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
    tmp=Path(td);train._FUSED_SETUP_CTX=toks,offs,d,ct,z,docs,td
    t=perf_counter(); b=token_bounds(lens[docs],2) if a.arm=='tokens' else count(len(docs),2)
    pool=mp.get_context('fork').Pool(2)
    try:
        pairs=pool.map(timed,[(i,int(b[i]),int(b[i+1])) for i in range(2)]); mid=perf_counter(); rs=[r for r,_ in pairs]; sizes=[int(r[1].sum()) for r in rs]; n=sum(sizes)
        for name,size in [('merged.u16',2*n),('merged_cats.u8',n)]:
            with (tmp/name).open('wb') as f:f.truncate(size)
        pool.map(train._fused_worker_merge,[(0,0,sizes[0],td),(1,sizes[0],sizes[1],td)])
    finally: pool.close();pool.join()
    end=perf_counter(); digest=hashlib.sha256()
    for name in ('merged.u16','merged_cats.u8'):digest.update((tmp/name).read_bytes())
    for idx in (1,2,3):digest.update(np.concatenate([r[idx] for r in rs]).tobytes())
    digest.update(json.dumps([v for r in rs for v in r[4]],ensure_ascii=True).encode())
    if a.replay:
        from replay import replay
        print(json.dumps(replay(tmp,a.seed)))
    print(json.dumps(dict(seed=a.seed,arm=a.arm,bounds=b.tolist(),input_per_worker=loads(lens[docs],b),worker_s=[s for _,s in pairs],pass1=mid-t,merge_join=end-mid,seconds=end-t,tokens=n,digest=digest.hexdigest(),full64_max=fullmax)))
