"""Isolate the parent/candidate merge with output offsets and inspect fallback behavior."""
import argparse, errno, hashlib, json, os, sys, tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
p=argparse.ArgumentParser();p.add_argument('trainer');a=p.parse_args()
sys.path.insert(0,str(Path(a.trainer).resolve()));import train
sys.path.insert(0,str(Path(__file__).resolve().parent));import range_merge as M

def edge(root):
    raw=bytes(range(37)); calls=[]
    def short(src,dst,n,start,offset):
        calls.append(start)
        if start>=8: raise OSError(errno.EXDEV,'test cross-device')
        return os.pwrite(dst,os.pread(src,min(n,4),start),offset)
    orig=os.pwrite
    for op in (short,None,lambda *a:0):
        (root/'a').write_bytes(raw);(root/'b').write_bytes(b'!'*50)
        with (root/'a').open('rb') as fi,(root/'b').open('r+b') as fo,patch.object(os,'pwrite',lambda fd,x,i:orig(fd,x[:3],i)):
            M.copy_span(fi.fileno(),fo.fileno(),5,len(raw),op)
        assert (root/'b').read_bytes()==b'!'*5+raw+b'!'*8
    with (root/'a').open('rb') as fi,(root/'b').open('r+b') as fo,patch.object(os,'pread',lambda *a:b''):
        try:M.copy_span(fi.fileno(),fo.fileno(),5,len(raw),None)
        except EOFError:pass
        else:raise AssertionError('unexpected EOF not reported')
    assert len(calls)>=2
    for n in ('tok_1.u16','cat_1.u8','merged.u16','merged_cats.u8'):(root/n).write_bytes(b'')
    assert M.merge((1,0,0,str(root)))==1

with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
    root=Path(d);edge(root); rng=np.random.default_rng(56); n=12<<20; arrays=[rng.bytes(n*2),rng.bytes(n)]; ops=(train._fused_worker_merge,M.merge); wall=[[],[]];off=11
    for i in range(6):
        for k in ((0,1) if i%2==0 else (1,0)):
            for buf,src,dst,width in zip(arrays,['tok_0.u16','cat_0.u8'],['merged.u16','merged_cats.u8'],[2,1]):
                (root/src).write_bytes(buf)
                with (root/dst).open('wb') as f:f.truncate((n+off+5)*width)
            t=perf_counter();ops[k]((0,off,n,d));wall[k].append(perf_counter()-t)
            for buf,dst,width in zip(arrays,['merged.u16','merged_cats.u8'],[2,1]): assert (root/dst).read_bytes()==bytes(off*width)+buf+bytes(5*width)
    # Untimed inspection: does this filesystem implement the syscall?
    with (root/'merged.u16').open('rb') as fi,(root/'probe').open('wb') as fo:
        try: probe=os.copy_file_range(fi.fileno(),fo.fileno(),1024,0,0)
        except (AttributeError,OSError) as e:probe=str(e)
    print(json.dumps(dict(seconds=wall,copy_range_probe=probe,bytes_per_trial=3*n,edge_checks=True)))
