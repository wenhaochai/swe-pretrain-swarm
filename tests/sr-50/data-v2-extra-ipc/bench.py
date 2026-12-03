"""CPU-only multi-process native gzip reader comparison. Run python -IB bench.py."""
import fcntl
import hashlib
import itertools
import json
import os
import struct
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

REF=Path('/opt/start/data_ref'); W=8; N=64; FRAME=struct.Struct('!Q')
assert hashlib.sha256((REF/'extra_stream.py').read_bytes()).hexdigest()=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
sys.path.insert(0,str(REF))
import extra_stream as es


def paths():
    files=sorted(Path('/data/train/extra').glob('*/sessions.jsonl.gz'))
    return [files[i] for i in sorted({0,len(files)//2,len(files)-1})]


def records():
    for f in paths():
        for stride,p in [(1,0),(2,0),(2,1)]:
            with closing(es._open_gz_lines(str(f))) as it:
                n=0
                for i,raw in enumerate(itertools.islice(it,N)):
                    n+=1; yield i%(stride*W)-p*W,raw
                assert n==N


def worker(mode,r,delay):
    src=sys.stdin.buffer; print('ready',flush=True); assert src.read(1)==b'G'
    t=time.perf_counter(); c=time.process_time(); h=hashlib.sha256(); count=size=0
    def consume(raw):
        nonlocal count,size
        h.update(len(raw).to_bytes(8,'little')); h.update(raw); count+=1; size+=len(raw)
        if delay and r==0:time.sleep(delay)
    if mode=='parallel':
        for dst,raw in records():
            if dst==r:consume(raw)
    else:
        while True:
            hdr=src.read(FRAME.size)
            if not hdr:break
            n,=FRAME.unpack(hdr); raw=src.read(n); assert len(raw)==n; consume(raw)
    print(json.dumps(dict(rank=r,count=count,size=size,digest=h.hexdigest(),wall=time.perf_counter()-t,cpu=time.process_time()-c)),flush=True)


def writeall(fd,data):
    v=memoryview(data)
    while len(v):
        sent=os.write(fd,v); assert sent>0; v=v[sent:]


def trial(mode,delay):
    kids=[]
    try:
        for r in range(W):
            p=subprocess.Popen([sys.executable,'-IB',__file__,mode,str(r),str(delay)],stdin=subprocess.PIPE,stdout=subprocess.PIPE); kids.append(p)
        assert all(p.stdout.readline()==b'ready\n' for p in kids)
        cap=[fcntl.fcntl(p.stdin,fcntl.F_GETPIPE_SZ) for p in kids]; t=time.perf_counter(); c=time.process_time()
        for p in kids:writeall(p.stdin.fileno(),b'G')
        if mode=='shared':
            for dst,raw in records():
                if 0<=dst<W:
                    fd=kids[dst].stdin.fileno(); writeall(fd,FRAME.pack(len(raw))); writeall(fd,raw)
        for p in kids:p.stdin.close()
        reports=[json.loads(p.stdout.readline()) for p in kids]; assert all(p.wait(timeout=10)==0 for p in kids)
        return dict(mode=mode,delay=delay,wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c+sum(r['cpu'] for r in reports),pipe_capacity=cap,ranks=reports)
    finally:
        for p in kids:
            if p.poll() is None:p.kill()
        for p in kids:p.wait()


def fixture():
    # No consumer drains rank 0. Once full, its pipe cannot accept the next frame;
    # a synchronous router cannot even attempt rank 1 until that write finishes.
    rd,wr=os.pipe()
    try:
        cap=fcntl.fcntl(wr,fcntl.F_GETPIPE_SZ); os.set_blocking(wr,False); writeall(wr,b'x'*cap)
        try:os.write(wr,b'x')
        except BlockingIOError:pass
        else:raise AssertionError('full pipe accepted byte')
        assert os.read(rd,cap)==b'x'*cap
    finally:os.close(rd); os.close(wr)
    rd,wr=os.pipe(); os.close(rd)
    try:
        try:writeall(wr,b'x')
        except BrokenPipeError:pass
        else:raise AssertionError('missing consumer not detected')
    finally:os.close(wr)
    return {'full_pipe_backpressures':True,'closed_consumer_detected':True,'kernel_capacity_bytes':cap}


if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
    else:
        oracle=json.loads((Path(__file__).resolve().parents[3]/'tests/sr-50/data-v2-extra-read-amplification/checked.json').read_text())['rows'][0]; f=fixture()
        for _ in records():pass
        runs=[]
        for delay in [0,.02]:
            for mode in ['parallel','shared','shared','parallel']:
                row=trial(mode,delay); runs.append(row)
                for i,r in enumerate(row['ranks']):
                    assert (r['rank'],r['count'],r['size'],r['digest'])==(i,oracle['lines_delivered'][i],oracle['bytes_delivered'][i],oracle['rank_digests'][i])
        print(json.dumps({'fixture':f,'runs':runs},indent=2))
