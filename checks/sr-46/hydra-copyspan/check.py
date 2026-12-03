"""Validate per-session paired hits and report pooled opportunity, not neural BPB."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent;r=json.loads((root/'results.json').read_bytes());docs=r['docs'];assert not sys.flags.optimize and hashlib.sha256((root/'run.py').read_bytes()).hexdigest()==r['sha256']
assert len(docs)==12 and sum(d['arg_bytes'] for d in docs)==134943 and sum(d['targets'] for d in docs)==39800
for bucket in ('arg','other'):
    delta=[]
    for d in docs:
        vals=[]
        for length in (1024,32768):
            cells=d['by_order'][f'{length}-{bucket}'];assert set(cells)=={'0','2','4','8'}
            assert all(0<=a and 0<=b and a+b<=n for n,a,b in cells.values()) and cells['0'][1:]==[0,0]
            vals.append(tuple(map(sum,zip(*cells.values()))))
        gain,loss=d['paired'][bucket];assert vals[1][1]-vals[0][1]==gain-loss and min(gain,loss)>=0 and vals[1][0]==vals[0][0]
        if bucket=='arg':assert vals[1][0]==d['targets']
        delta.append(gain-loss)
    for length in (1024,32768):
        cells=[d['by_order'][f'{length}-{bucket}'] for d in docs]; groups={k:list(map(sum,zip(*(c[k] for c in cells)))) for k in ('0','2','4','8')};n,hit,rot=map(sum,zip(*groups.values()));active=n-groups['0'][0]
        print(length,bucket,'targets, active, hits, rotated hits:',n,active,hit,rot,'coverage/precision:',round(active/n,5),round(hit/active,5),'order: [count, hits, rotated]',groups)
    print(bucket,'short miss -> long hit, short hit -> long miss:',list(map(sum,zip(*(d['paired'][bucket] for d in docs)))),'net gains/losses/ties (sessions):',sum(x>0 for x in delta),sum(x<0 for x in delta),delta.count(0))
