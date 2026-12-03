"""Isolate the buffered primary label flush, not the tagger or DDP barrier."""
import hashlib, json, os, sys, tempfile, time
from collections import deque
from pathlib import Path
import numpy as np

cap=os.sysconf('SC_IOV_MAX'); assert cap>0

def writev(fd,parts,offset,limit=cap,send=os.pwritev):
    from itertools import islice
    q=deque(memoryview(x).cast('B') for x in parts if len(x)); start=offset
    while q:
        chunk=list(islice(q,limit)); n=send(fd,chunk,offset)
        if not 0<n<=sum(map(len,chunk)): raise OSError('invalid write progress')
        offset+=n
        while n and n>=len(q[0]): n-=len(q.popleft())
        if n: q[0]=q[0][n:]
    return offset-start

parts=[b'',b'ab',b'cdef',b'ghi',b'',b'j']
for limit in (1,2,3,4):
    for maxbytes in range(1,12):
        buf=bytearray(b'_'*16)
        def send(fd,iov,off):
            assert len(iov)<=limit; payload=b''.join(iov)[:maxbytes];buf[off:off+len(payload)]=payload;return len(payload)
        assert writev(-1,parts,3,limit,send)==10 and buf==b'___abcdefghij___'
try: writev(-1,[b'x'],0,1,lambda *args:0)
except OSError: pass
else: raise AssertionError('zero progress not rejected')

offs=np.load('/data/train/offsets.npy',allow_pickle=False); rng=np.random.default_rng(8317); groups=[]; g=[]; size=0
for i in np.linspace(0,len(offs)-1,1024,dtype=np.int64):
    lo,hi=map(int,offs[i]); arr=rng.integers(0,9,hi-lo,dtype=np.uint8)
    if len(arr):g.append(arr);size+=len(arr)
    if size>=8<<20: groups.append(g);g=[];size=0
if g:groups.append(g)
want=hashlib.sha256(); total=0
for g in groups:
    for a in g:want.update(a);total+=len(a)
assert len(groups)>=2
runs=[]
for arm in ('native','vector','native','vector','vector','native'):
    with tempfile.TemporaryFile(dir='/tmp') as f:
        f.truncate(total);fd=f.fileno();off=0;c=time.process_time_ns();w=time.perf_counter_ns()
        for g in groups:
            if arm=='native':
                raw=np.concatenate(g).tobytes();n=os.pwrite(fd,raw,off);assert n==len(raw)
            else:n=writev(fd,g,off)
            off+=n
        cpu=time.process_time_ns()-c;wall=time.perf_counter_ns()-w
        assert off==total and hashlib.file_digest(f,'sha256').digest()==want.digest()
        runs.append(dict(arm=arm,cpu_ns=cpu,elapsed_ns=wall))
with Path(sys.argv[1]).open('x') as f:json.dump(dict(bytes=total,groups=list(map(len,groups)),iov_max=cap,sha256=want.hexdigest(),warm=runs[:2],measured=runs[2:]),f,indent=2);f.write('\n')
