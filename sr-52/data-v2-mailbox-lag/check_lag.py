"""Measure one-slot producer/consumer lag with real payloads; no GPU trainer."""
from concurrent.futures import ThreadPoolExecutor
from threading import local
import multiprocessing as mp
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-shared-read'))
from check import compare,closing,es,islice,json,patch,sha256,SimpleNamespace

CAP=1<<20
N=8


def stream(info,rank):
    return es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=rank,world=8,discovered_info=info)


def producer(info,sub,buf,length,sent,reason,cv,done,stop,work):
    view=memoryview(buf).cast('B'); s=stream(info,0); mod=8*(s.lang_sorted_stride if sub in s._lang_sorted_subs else 1); n=0
    try:
        with closing(es._open_gz_lines(info['paths'][sub])) as it:
            for j,raw in enumerate(it):
                if stop.is_set():return
                n+=len(raw); i=j%mod
                if i>=8 or reason[i] or sent[i]==N:continue
                if not es._fast_accept_raw_line(raw,s.require_res1,s.require_think,s.require_tool_call):continue
                try:obj=json.loads(raw)
                except (ValueError,UnicodeError):continue
                if s.require_res1 and obj.get('resolved') not in (1,True):continue
                text=obj.get('text');
                if not text or len(text)<256:continue
                if sub in s._strip_stub_subs:text=es._strip_trailing_empty_args_turn(text)
                if s.require_think and '<think>' not in text or s.require_tool_call and '<tool_call>' not in text:continue
                data=text.encode()
                with cv:
                    if len(data)>CAP:reason[i]=2
                    elif length[i]:reason[i]=1
                    else:
                        view[i*CAP:i*CAP+len(data)]=data;length[i]=len(data);sent[i]+=1
                    cv.notify_all()
                if all(reason[k] or sent[k]==N for k in range(8)):break
    finally:
        with cv:work.value=n;done.value=1;cv.notify_all()


def trial(info,sub,tok,reference=None):
    expected,stock=reference if reference is not None else compare(info,sub,False);ctx=mp.get_context('spawn');buf=ctx.RawArray('B',CAP*8);view=memoryview(buf).cast('B');arrays=[ctx.RawArray('i',8) for _ in range(3)];length,sent,reason=arrays;cv=ctx.Condition();done=ctx.RawValue('b',0);stop=ctx.Event();work=ctx.RawValue('Q',0);p=ctx.Process(target=producer,args=(info,sub,buf,*arrays,cv,done,stop,work)); tls=local();orig=es._open_gz_lines
    def counted(path):
        with closing(orig(path)) as g:
            for raw in g:tls.n+=len(raw);yield raw
    def consume(i):
        tls.n=0; out=[];tokens=0
        def accept(data):
            nonlocal tokens
            tokens+=len(tok.encode_to_numpy(data.decode()));out.append(sha256(data).digest())
        while len(out)<N:
            with cv:
                assert cv.wait_for(lambda:length[i] or reason[i] or done.value,timeout=120)
                if not length[i]:break
                data=bytes(view[i*CAP:i*CAP+length[i]]);length[i]=0
            accept(data)
        if len(out)<N:
            assert reason[i] and len(out)==sent[i]
            with closing(stream(info,i)._iter_subset_docs(sub)) as it:
                for text in islice(it,len(out),N):accept(text.encode())
        assert out==expected[i] and tokens>0;return tls.n,tokens
    p.start()
    try:
        with patch.object(es,'_open_gz_lines',counted),ThreadPoolExecutor(8) as pool:results=list(pool.map(consume,range(8)))
        p.join(5);assert p.exitcode==0
    finally:
        stop.set();p.join(5)
        if p.is_alive():p.terminate();p.join();raise RuntimeError('forced cleanup')
        p.close()
    return dict(sent=list(sent),reason=list(reason),direct=sum(sent),line_bytes=work.value+sum(x for x,_ in results),stock_bytes=stock['logical_line_bytes'],tokens=sum(y for _,y in results),passed=sum(sent)>=48)


if __name__=='__main__':
    import train as tr
    import numpy as np
    toks,off=tr.load_source_tokens('/data/train');fit=np.random.default_rng(5241).choice(len(off),64,replace=False);tok=tr.fit_copy_tokenizer(toks,off[fit],tr.SourceDecoder('/data/tokenizer/tokenizer.json'),8192,64,52,max_mb=4.)
    info=es.auto_discover_subsets('/data/train');subs=sorted(info['weights'],key=lambda x:(-x[1],x[0]))[:2];assert len(subs)==2
    for j,(sub,_) in enumerate(subs):print(json.dumps(dict(panel=j,**trial(info,sub,tok))),flush=True)
