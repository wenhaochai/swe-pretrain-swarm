"""Compare existing raw learned checkpoints against the final no-memory trunk."""
import hashlib,json,math,sys
from pathlib import Path
root=Path('/workspace'); ref=root/'hydra-memoryage46'; costs=root/'hydra-rescal-stepcost46/aggregate.json'; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert not sys.flags.optimize
assert sha(costs)=='bd3b11d36fe6e6db5af0b8f8a80011bdb623f0a36e31fee1415771941f236c31'; old=json.loads(costs.read_bytes())
learn=['411f6303754e7c840ad2285009f60c1c2e30ebf696eab234c33b9b245a748ca2','b683f22a3278ccb05c661b8ac63e5478b7585534b9f04ae96c8189dba2630032']; absent=['bf206549466ea7a2b39b6b4572dc7f4f9e5ccacf09bc071b5249bfd352419feb','747e2a13170ac1bea31f4c8d3c2e9651915bb1d7c79af0195b838c301079185c']
for i,seed in enumerate(('46211','46212')):
    x,y=[ref/f'{seed}-{a}.json' for a in ('learned','absent')]; assert [sha(x),sha(y)]==[learn[i],absent[i]]; x,y=[json.loads(p.read_bytes()) for p in (x,y)]; v=old['seeds'][seed]; den=[v['arg_bytes'],v['other_tokens']]; assert den==[x['per_repo_bytes'],x['other_tokens']]==[y['per_repo_bytes'],y['other_tokens']]; assert list(map(sum,den))==[3924,12746]; assert v['checkpoints']['256']['raw']==x['runs']['256']['native']; base=y['runs']['256']['native']
    for st,cell in v['checkpoints'].items():
        row=[]
        for k,ns in zip(('arg_bits','other_bits'),den):
            d=[a-b for a,b in zip(cell['raw'][k],base[k],strict=True)]; assert len(d)==14 and all(map(math.isfinite,d)); row.extend([round(sum(d)/sum(ns),7),sum(a<0 for a in d)])
        print(seed,st,'learned minus absent256; arg BPB/wins, other BPT/wins',*row)
