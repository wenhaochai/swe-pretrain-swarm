"""Summarize paired passes without refitting the tokenizer."""
from pathlib import Path
import hashlib,json,math,statistics as st
root=Path(__file__).resolve().parent;r=json.loads((root/'results.json').read_bytes()); assert r['rows']==24 and r['panels']==12 and r['positions']==627789 and r['refs_count']==[31905,24702]
for p,k in [('run.py','run_sha'),('rank.py','rank_sha')]:assert hashlib.sha256((root/p).read_bytes()).hexdigest()==r[k]
ms=r['paired_ms'];assert len(ms)==9 and all(set(t)=={'sort','rank'} and all(len(v)==2 and all(math.isfinite(x) and x>0 for x in v) for v in t.values()) for t in ms)
for i,name in enumerate(('thread CPU','elapsed')):
    x=[t['sort'][i] for t in ms];y=[t['rank'][i] for t in ms];ratio=[a/b for a,b in zip(x,y)]; print(name,'24-window median ms sort/rank:',round(st.median(x),3),round(st.median(y),3),'paired speedup min/median/max:',*(round(fn(ratio),3) for fn in (min,st.median,max)),'wins',sum(q>1 for q in ratio),'of',len(ms))
