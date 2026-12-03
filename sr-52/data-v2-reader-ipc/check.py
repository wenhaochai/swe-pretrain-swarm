"""Transport fixture: one producer process, consumers represented by the parent."""
from ctypes import sizeof
import json
import multiprocessing as mp
from time import monotonic,sleep

RANKS=8
CAP=65536
N=32


def payload(i,j):
    n=CAP+1 if (i,j)==(3,3) else 23+(i*821+j*521)%24000
    return bytes((i,j%251))* (n//2)+bytes([i])*(n%2)


def produce(buf,length,sent,detached,cv,stop,active,done,n):
    view=memoryview(buf).cast('B')
    try:
        for j in range(n):
            for i in range(RANKS):
                if stop.is_set():return
                value=payload(i,j)
                with cv:
                    if detached[i]:continue
                    if len(value)>CAP:detached[i]=2
                    elif length[i]:detached[i]=1
                    else:
                        view[i*CAP:i*CAP+len(value)]=value;length[i]=len(value);sent[i]+=1
                    cv.notify_all()
            active.set();sleep(.002)
    finally:
        with cv:done.value=1;cv.notify_all()


def trial(cancel=False):
    ctx=mp.get_context('spawn'); buf=ctx.RawArray('B',RANKS*CAP);assert sizeof(buf)==524288
    length,sent,det=[ctx.RawArray('i',RANKS) for _ in range(3)];cv=ctx.Condition();stop=ctx.Event();active=ctx.Event();done=ctx.RawValue('b',0)
    p=ctx.Process(target=produce,args=(buf,length,sent,det,cv,stop,active,done,100000 if cancel else N));p.start()
    try:
        assert active.wait(20)
        if cancel:
            assert p.is_alive() and not done.value and sum(sent)>0
            t=monotonic();stop.set();p.join(2);elapsed=monotonic()-t;assert p.exitcode==0 and elapsed<2
            return dict(cancel_s=elapsed,exitcode=p.exitcode)
        view=memoryview(buf).cast('B');received=[[] for _ in range(RANKS)]
        def drain(i):
            with cv:
                if length[i]:
                    received[i].append(bytes(view[i*CAP:i*CAP+length[i]]));length[i]=0
                replay=bool(det[i]); finished=bool(done.value)
            if replay and len(received[i])<N:
                assert len(received[i])==sent[i];received[i].extend(payload(i,k) for k in range(sent[i],N))
            elif finished:assert len(received[i])==N
        deadline=monotonic()+20
        while min(map(len,received[1:]))<N:
            assert monotonic()<deadline
            for i in range(1,RANKS):drain(i)
            with cv:cv.wait(timeout=.0005)
        assert not received[0] and det[0]==1;drain(0);p.join(2);assert p.exitcode==0
        for i in range(RANKS):assert received[i]==[payload(i,j) for j in range(N)]
        assert det[3]==2, 'rank 3 detached before reaching oversized record'
        return dict(positions=N*RANKS,shared_payload_bytes=sizeof(buf),sent=list(sent),detach_reason=list(det),exitcode=p.exitcode)
    finally:
        stop.set();p.join(2)
        if p.is_alive():p.terminate();p.join();raise RuntimeError('forced shutdown')
        p.close()


if __name__=='__main__':
    print(json.dumps(dict(delivery=trial(),cancel=trial(True))),flush=True)
