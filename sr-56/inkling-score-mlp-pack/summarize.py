"""Summarize four completed check.py records (no inferred or partial cases)."""
import json,sys
from pathlib import Path
from statistics import median
root=Path(sys.argv[1]);cases=[]
for s in (56,57):
    for arm in ('stock','trained'):
        r=json.loads((root/f'score-gu-{s}-{arm}.json').read_text());assert r['seed']==s and r['trained']==(arm=='trained')
        assert len(r['seconds'])==6 and all(len(x)==3 for x in r['seconds'])
        assert r['split_over_packed']==median(b/c for a,b,c in r['seconds'])
        assert r['bytes'][0]==r['bytes'][1]
        cases.append(r)
print(json.dumps(cases,indent=2))
