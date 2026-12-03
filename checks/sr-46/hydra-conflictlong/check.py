"""Deterministic bounds vs both fixed comparators, without needing trained probabilities."""
from pathlib import Path
import json,math,hashlib
root=Path(__file__).resolve().parent;r=json.loads((root/'results.json').read_bytes());docs=r['docs'];assert len(docs)==24 and r['excluded']==76 and r['source_sha']==hashlib.sha256((root/'run.py').read_bytes()).hexdigest()
for bucket in ('arg','other'):
    totden=sum(d['bytes'] if bucket=='arg' else sum(n for n,h in d[bucket]) for d in docs); bounds=[];count=[[0,0] for _ in range(4)]
    for d in docs:
        assert d['windows']>=1 and d['bytes']>0;c=d[bucket];assert all(type(h)==int and 0<=h<=n for n,h in c) and c[0][1]==0
        for to,(n,h) in zip(count,c):to[0]+=n;to[1]+=h
        wrong=c[3][0]-c[3][1];highwrong=sum(n-h for n,h in c[1:3]);highhit=sum(h for n,h in c[1:3]);bounds.append([-2*wrong,2*(c[3][1]-wrong),2*(highwrong-highhit),2*highwrong])
    totals=[sum(z)/totden for z in zip(*bounds)];print(bucket,'denominator',totden,'[targets,hits] inactive/first/agree/conflict',count);print('conflict-only minus uniform .8 interval',*totals[:2],'; vs uniform .2',*totals[2:],'sessions guaranteed better vs .8',sum(z[1]<0 for z in bounds),'of',len(docs));miss=sum(n-h for n,h in count[1:]);cm=count[3][0]-count[3][1];base=miss*(-math.log2(.2))/totden; print('wrong-copy floors fixed .8, conflict-only, fixed .2:',base,base-2*cm/totden,miss*(-math.log2(.8))/totden)
