"""Train-only observer of raw line demand for real v2 producer windows. No spools or trainer."""
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES']=''
ref=Path('/opt/start/data_ref');tokenizer,out=map(Path,sys.argv[1:])
pins={'extra_stream.py':'afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0','train.py':'468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95','model.py':'45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd'}
for k,v in pins.items():assert hashlib.sha256((ref/k).read_bytes()).hexdigest()==v
assert hashlib.sha256(tokenizer.read_bytes()).hexdigest()=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(ref))
import train as tr
import extra_stream as es

train='/data/train'; T=32768; tok=tr.M.CopyTikTok.load(str(tokenizer)); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
info=es.auto_discover_subsets(train); keys=[k for k,_ in info['weights']]; assert len(keys)>=2
res=dict(status='incomplete',pins=pins,weights=info['weights'],T=T,ranks={})

def save():
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(res,indent=2)+'\n');tmp.replace(out)


def observe(rank):
    s=es.ExtraWindowStream(train,tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T,n_workers=2,max_queue=40)
    lock=threading.Lock(); tls=threading.local();sizes={k:[] for k in keys}; assigned=s._iter_subset_docs; accept=es._fast_accept_raw_line
    def iterator(k):
        it=assigned(k)
        while True:
            tls.key=k
            try:doc=next(it)
            except StopIteration:return
            yield doc
    def counted(raw,*args):
        with lock:sizes[tls.key].append(len(raw)+8)
        return accept(raw,*args)
    def snapshot():
        with lock:data={k:list(v) for k,v in sizes.items()}
        detail={}
        for k,lines in data.items():
            d=dict(records=len(lines),framed=sum(lines),capacity={})
            for mib in [1,8]:
                cap=(mib<<20)//len(keys); used=0;count=0
                for n in lines:
                    if n>cap-used:break
                    used+=n;count+=1
                d['capacity'][mib]=dict(bytes=used,records=count)
            detail[k]=d
        return detail
    s._iter_subset_docs=iterator; cases=[]; res['ranks'][rank]=cases;save()
    with patch.object(es,'_fast_accept_raw_line',counted):
        assert s.start() and len(s._threads)==2;workers=s._threads[:];start=time.monotonic();popped=0;eligible=0
        try:
            while popped<32:
                assert time.monotonic()-start<160 and all(w.is_alive() for w in workers),'worker timeout/exit'
                win=s.try_pop_window(T)
                if win is None:time.sleep(.003);continue
                popped+=1;assert len(win)==3 and all(a.shape==(T,) for a in win);eligible+=int(win[2].sum())
                if popped in (16,32):
                    cases.append(dict(popped=popped,eligible_slots=eligible,sources=snapshot()));save()
        finally:s.stop()
        assert not any(w.is_alive() for w in workers); assert s.wins_popped==32
        assert sum(map(len,sizes.values()))==s.docs_read

save()
for rank in [1,6]:observe(rank)
res['status']='complete';save()
