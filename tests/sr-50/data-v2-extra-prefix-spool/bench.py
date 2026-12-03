"""Isolated CPU experiment. No fitted data or persistent spool. python -IB bench.py"""
from contextlib import closing
import hashlib
import itertools
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[3]
b=runpy.run_path(str(ROOT/'tests/sr-50/data-v2-extra-ipc/bench.py')); W,N,F=b['W'],b['N'],b['FRAME']; es=b['es']

def records(first=0):
    # Pass identifiers are local to this deterministic finite schedule, not production constants.
    schedule=[(f,s,p) for f in b['paths']() for s,p in [(1,0),(2,0),(2,1)]]
    for g,(f,s,p) in enumerate(schedule):
        if g<first:continue
        with closing(es._open_gz_lines(str(f))) as it:
            n=0
            for i,line in enumerate(itertools.islice(it,N)):
                n+=1;yield g,i,i%(W*s)-W*p,line
            assert n==N


def build(fds,cap):
    used=[0]*W; resume=[None]*W
    for g,i,r,line in records():
        if not 0<=r<W or resume[r] is not None:continue
        n=F.size+len(line)
        if n>cap-used[r]:resume[r]=(g,i);continue
        b['writeall'](fds[r],F.pack(len(line))); b['writeall'](fds[r],line);used[r]+=n
    for r,fd in enumerate(fds):assert os.fstat(fd).st_size==used[r]<=cap
    return used,resume


def worker(rank,fd,delay):
    print('ready',flush=True);state=json.loads(sys.stdin.readline());c=time.process_time();t=time.perf_counter();h=hashlib.sha256();size=0;cached=0;native=0
    def consume(raw):
        nonlocal size
        h.update(len(raw).to_bytes(8,'little'));h.update(raw);size+=len(raw)
        if delay and rank==0:time.sleep(delay)
    if fd>=0:
        os.lseek(fd,0,os.SEEK_SET)
        with os.fdopen(fd,'rb') as src:
            while hdr:=src.read(F.size):
                n,=F.unpack(hdr);raw=src.read(n);assert len(raw)==n;consume(raw);cached+=1
    if state is not None:
        g0,i0=state
        for g,i,r,raw in records(g0):
            if r==rank and (g,i)>=(g0,i0):consume(raw);native+=1
    print(json.dumps(dict(cached=cached,native=native,size=size,digest=h.hexdigest(),cpu=time.process_time()-c,wall=time.perf_counter()-t)),flush=True)


def trial(mib,delay):
    kids=[];fds=[]
    try:
        for r in range(W):
            fd=-1
            if mib:
                with tempfile.TemporaryFile(dir='/dev/shm') as spool:fd=os.dup(spool.fileno())
            fds.append(fd)
            kids.append(subprocess.Popen([sys.executable,'-IB',__file__,str(r),str(fd),str(delay)],pass_fds=(fd,) if mib else (),stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        assert all(p.stdout.readline()==b'ready\n' for p in kids)
        c=time.process_time();t=time.perf_counter()
        sizes,states=build(fds,mib<<20) if mib else ([0]*W,[(0,0)]*W)
        setup=time.perf_counter()-t
        for k,state in zip(kids,states):k.stdin.write(json.dumps(state).encode()+b'\n');k.stdin.close()
        ranks=[json.loads(p.stdout.readline()) for p in kids];assert all(p.wait(timeout=15)==0 for p in kids)
        return dict(mib=mib,delay=delay,setup=setup,wall=time.perf_counter()-t,cpu=time.process_time()-c+sum(r['cpu'] for r in ranks),sizes=sizes,states=states,ranks=ranks)
    finally:
        for k in kids:
            if k.poll() is None:k.kill()
        for k in kids:k.wait()
        for fd in fds:
            if fd>=0:os.close(fd)


if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))
    else:
        oracle=json.loads((ROOT/'tests/sr-50/data-v2-extra-read-amplification/checked.json').read_text())['rows'][0]; rows=[]
        for _ in records():pass
        for delay in (0,.02):
            for mib in (0,1,8,8,1,0):
                row=trial(mib,delay)
                for i,r in enumerate(row['ranks']):assert (r['cached']+r['native'],r['size'],r['digest'])==(oracle['lines_delivered'][i],oracle['bytes_delivered'][i],oracle['rank_digests'][i])
                rows.append(row)
        print(json.dumps(rows,indent=2))
