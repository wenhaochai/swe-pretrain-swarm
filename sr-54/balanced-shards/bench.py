"""python -I bench.py /data [number of regularly spaced sessions]."""
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'),'/task']
import train as T
from work_split import token_bounds


def run_worker(task):
    t = time.perf_counter()
    res = T._fused_worker_pass1(task)
    return res,time.perf_counter()-t


def share(offs,ix,bounds):
    ls = (offs[ix,1]-offs[ix,0]).astype(np.int64)
    totals = np.add.reduceat(ls,bounds[:-1]); return max(totals)/totals.mean()


def main(root,n):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    toks,offs = T.load_source_tokens(root/'train')
    for lengths in ([0],[1,1,1],[0,50000,0,0,0,1,2],[4,1,0,13,99]):
        ends=np.cumsum(lengths); s=np.stack([ends-lengths,ends],1)
        for w in range(1,len(lengths)+1):
            b=token_bounds(s,np.arange(len(s)),w);assert b[0]==0 and b[-1]==len(s) and np.all(np.diff(b)>0) and len(b)==w+1
    all_ix=np.arange(len(offs))
    for w in (4,16,64):
        a=np.linspace(0,len(offs),w+1,dtype=np.int64);b=token_bounds(offs,all_ix,w)
        print('all-train proxy W/max-to-mean',w,share(offs,all_ix,a),share(offs,all_ix,b),flush=True)
    ix=np.linspace(0,len(offs)-1,n,dtype=np.int64);w=4
    dec=T.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=T.fit_copy_tokenizer(toks,offs,dec,4096,32,5460,slice_toks=1024,max_mb=4)
    tagger=T.ToolArgsTokenTagger(codec)
    # Warm source page cache equally; exclude fit, decode-table construction and page prefetch from timer.
    _=dec.decode_body(toks,*map(int,offs[ix[0]])); _=sum(int(toks[a:b:1024].sum()) for a,b in offs[ix])
    expected=None; timing=[[],[]]; work=[[],[]]
    for i in range(6):
        for j in (i%2,1-i%2):
            with tempfile.TemporaryDirectory() as tmp:
                t=time.perf_counter()
                b=token_bounds(offs,ix,w) if j else np.linspace(0,len(ix),w+1,dtype=np.int64)
                tasks=[(k,int(b[k]),int(b[k+1])) for k in range(w)]
                T._FUSED_SETUP_CTX=(toks,offs,dec,codec,tagger,ix,tmp)
                with mp.get_context('fork').Pool(w) as pool:
                    results=pool.map(run_worker,tasks)
                    rows=[r for r,dt in results]; lens=[int(row[1].sum()) for row in rows];total=sum(lens)
                    for name,size in [('merged.u16',2),('merged_cats.u8',1)]:
                        with (Path(tmp)/name).open('wb') as f:f.truncate(total*size)
                    starts=np.cumsum([0]+lens[:-1]); pool.map(T._fused_worker_merge,[(k,int(starts[k]),lens[k],tmp) for k in range(w)])
                timing[j].append(time.perf_counter()-t);work[j].append([dt for _,dt in results])
                h=hashlib.sha256()
                for name in ('merged.u16','merged_cats.u8'):
                    with (Path(tmp)/name).open('rb') as f:h.update(hashlib.file_digest(f,'sha256').digest())
                for k in (1,2,3):h.update(np.concatenate([r[k] for r in rows]).tobytes())
                names=[name for r in rows for name in r[4]];key=(h.hexdigest(),names)
                if expected is None:expected=key
                assert key==expected
        print('block',i,'seconds',*[a[-1] for a in timing],flush=True)
    print('docs',n,'workers',w,'tokens',total,'digest',h.hexdigest(),'medians',list(map(statistics.median,timing)),flush=True)
    print('max/mean worker elapsed per block',[[round(max(x)/statistics.mean(x),3) for x in a] for a in work],flush=True)


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 256)
