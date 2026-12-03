"""Check older-witness causality, replay counts, and bound the conflict-only change."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
witnesses = runpy.run_path(str(root/'run.py'))['witnesses']

def reference(row,eos):
    start=0
    for i,t in enumerate(row):
        if t==eos:
            start=i+1; yield -1,-1,0; continue
        for k in (8,4,2):
            if i+1-start < k: continue
            key=row[i+1-k:i+1]
            vals=[row[j+1] for j in range(start+k-1,i) if row[j+1-k:j+1]==key]
            if vals:
                yield vals[-1], vals[-2] if len(vals)>1 else -1, k
                break
        else: yield -1,-1,0

rows=0
for n in range(9):
    for row in itertools.product((0,1,99),repeat=n):
        ans=list(witnesses(row,99)); assert ans==list(reference(row,99)); cut=n//2
        assert ans[:cut]==list(witnesses(row[:cut],99)); rows+=1
for k in (2,4,8):
    row=[]; key=list(range(50,50+k))
    for i,token in enumerate([4,5,6,7]): row += [70+i]+key+[token]
    ans=list(witnesses(row,99)); assert ans==list(reference(row,99)) and ans[-2]==(6,5,k)
print('Older/latest oracle:',rows,'exhaustive rows, plus 2/4/8 conflict fixtures')
r=json.loads((root/'counts.json').read_bytes()); p=Path('/workspace/hydra-conflictlong46/results.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='c9ee1fa8a320375967611af3e87ad2dfd8509bfcd0afbde465a5d895de0e85e8'
assert r['source_sha']==hashlib.sha256((root/'run.py').read_bytes()).hexdigest() and len(r['docs'])==24
for b,denkey in [('arg','arg_bytes'),('other','other_targets')]:
    den=0; totals=[0,0,0]; upper=[]
    for doc,old in zip(r['docs'],json.loads(p.read_bytes())['docs'],strict=True):
        assert doc['arg_bytes']==old['bytes'] and doc['other_targets']==sum(n for n,_ in old['other']) and doc['windows']==old['windows']; n,h=old[b][3]
        counts=doc[b]; assert len(counts)==3 and all(type(x) is int and x>=0 for x in counts) and sum(counts)==n and counts[0]==h
        den+=doc[denkey]; totals=[u+v for u,v in zip(totals,counts)]; upper.append(counts[0]-counts[1]*math.log2(9/8))
    latest,older,neither=totals
    # P_new/P_old for latest hit=(.8*p+.1)/(.8*p+.2). For older hit=(.8*p+.1)/(.8*p).
    # With p in (0,1], latest costs at most 1 bit; older saves at least log2(9/8).
    # Give a sufficient condition: each older hit with p <= threshold saves >= latest/older bits.
    threshold=.125/math.expm1(math.log(2)*latest/older)
    print(b, 'denominator',den,'conflict latest/older/neither',latest,older,neither,
          'older share of latest misses',format(older/(older+neither),'.5f'),
          'max delta per denominator',format(sum(upper)/den,'.8f'),'negative upper sessions',sum(u<0 for u in upper),
          'sufficient older-hit base p threshold for pooled non-increase',format(threshold,'.6f'))
