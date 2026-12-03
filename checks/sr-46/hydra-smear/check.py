"""Check pooled effects and exact raw-control replay; no corpus or model needed."""
import hashlib,json,math,sys
from pathlib import Path
p=Path(__file__).resolve().parent; base=Path('/workspace/hydra-rescal46/result.json'); old=json.loads(base.read_bytes()); sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest(); assert not sys.flags.optimize
for seed in (46211,46212):
    r=json.loads((p/f'seed{seed}.json').read_bytes()); cell=r['runs']; assert r['seed']==seed and r['source_sha256']==sha(p/'run.py') and r['baseline_sha']==sha(base) and r['steps']==32 and r['seconds']>0
    assert set(cell)=={'raw','shrink','lag'} and cell['raw']==old['runs'][str(seed)]['raw']; n=[r['per_repo_bytes'],r['other_tokens']]; assert n==[old['per_repo_bytes'],old['other_tokens']] and list(map(sum,n))==[3924,12746]
    for left,right in [('shrink','raw'),('lag','raw'),('lag','shrink')]:
        row=[]
        for k,den in zip(('arg_bits','other_bits'),n):
            a,b=cell[left][k],cell[right][k]; assert len(a)==len(b)==len(den)==14 and all(math.isfinite(v) and v>0 for v in a+b); delta=[x-y for x,y in zip(a,b)]; row.extend([round(sum(delta)/sum(den),7),sum(v<0 for v in delta)])
        print(seed,left,'minus',right,'delta arg BPB, wins, delta other BPT, wins',*row)
