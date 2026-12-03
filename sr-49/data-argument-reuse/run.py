"""Exact argument coverage on TRAIN. No arguments, identities or hashes are persisted."""
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('density',HERE.parent/'data-extra-byte-density/run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


def docs(info,sub,start,stop,held):
    path=info['paths'][sub] if sub else d.ROOT/'sessions.jsonl.gz'
    for raw in itertools.islice(d.es._open_gz_lines(str(path)),start,stop):
        if not d.es._fast_accept_raw_line(raw,info['require_res1'],info['require_think'],info['require_tool_call']):continue
        obj=json.loads(raw);k=d.es.canon_repo_key(obj.get('repo_key') or obj.get('repo') or '');text=obj['text']
        if not k or (info['require_res1'] and obj.get('resolved') not in (1,True)) or len(text)<256:continue
        if (int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],'big')%4==0)!=held:continue
        if sub in info['strip_stub']:text=d.es._strip_trailing_empty_args_turn(text)
        if (info['require_think'] and '<think>' not in text) or (info['require_tool_call'] and '<tool_call>' not in text):continue
        args=[text[a:b].encode() for a,b in d.tool_args_spans(text,d.tool_call_spans(text,d.assistant_spans(text))) if b>a]
        if args:yield k,args


def bank(it):
    seen=set();repos=set();n=size=0
    for k,args in itertools.islice(it,192):
        repos.add(k);n+=1;size+=sum(map(len,args));seen.update(args)
    assert n==192
    return repos,seen,dict(docs=n,repos=len(repos),argument_bytes=size,distinct_arguments=len(seen))


def main():
    info=d.es.auto_discover_subsets(str(d.ROOT));iters={s:docs(info,s,96,None,False) for s,w in info['weights']}
    sched=[s for s,w in info['weights'] for _ in range(w)]
    rn,native,sn=bank(docs(info,None,192,None,False));re,extra,se=bank(next(iters[s]) for s in itertools.cycle(sched))
    rows=[]
    for start in (4032,5056):
        counts={t:Counter() for t in (0,64)};repos=set();nd=0
        for k,args in docs(info,None,start,start+1024,True):
            repos.add(k);nd+=1
            for a in args:
                n=len(a);hn=a in native;he=a in extra
                for t,c in counts.items():
                    if n>=t:c.update(total=n,native=n*hn,extra=n*he,both=n*(hn and he))
        assert repos and not repos&(rn|re)
        for c in counts.values():
            assert 0<=c['both']<=min(c['native'],c['extra'])<=max(c['native'],c['extra'])<=c['total']
            c['native_frac']=c['native']/c['total'];c['extra_frac']=c['extra']/c['total']
        rows.append(dict(raw_start=start,docs=nd,repos=len(repos),by_min_bytes=counts))
    print(json.dumps(dict(native=sn,extra=se,panels=rows,scope='Whole-argument occurrence-byte coverage. Equal donor docs, not bytes; same held fold across panels. Ideal weighted extra document draws, not packed batches or BPB.'),indent=2))

if __name__=='__main__':main()
