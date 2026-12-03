"""Independently verify completed controls and tabulate plain-text pooled scores."""
import hashlib
import json
import math
import sys
from pathlib import Path

assert not sys.flags.optimize
root=Path(__file__).resolve().parent
assert len(sys.argv)<=2
results=Path(sys.argv[1]) if len(sys.argv)==2 else root
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={46211:'5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65',46212:'6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db'}
den={'original':[3924,1562,12746],'transfer':[7962,3002,29702]}
data={}
for seed,pin in pins.items():
    j=json.loads((results/f'{seed}.json').read_bytes()); data[seed]=j
    path=root.parent/'hydra-repotransfer46'/f'{seed}-scaled.json'; archive=json.loads(path.read_bytes())
    assert sha(path)==pin==j['archive'] and j['runner']==sha(root/'run.py')
    assert j['seed']==seed and j['cpu']=={46211:34,46212:35}[seed] and j['dev_events']==0 and j['seconds']>0
    assert j['denominators']==den and set(j['runs'])=={'0','32','96','256'}
    for age,v in j['runs'].items():
        assert set(v)=={'aligned','shift'}
        for arm,panels in v.items():
            assert set(panels)==set(den)
            for panel,totals in panels.items():
                assert set(totals)=={'arg_bits','other_bits'}
                for bucket,n in totals.items():
                    assert math.isfinite(n) and n>0
                    if age!='0' and arm=='aligned': assert n==sum(archive['runs'][age][panel][bucket])
print('Raw pooled scores; difference = shift minus fresh aligned (negative favors shift).')
print('panel     step seed      | aligned_BPB shifted_BPB       d_BPB | aligned_BPT shifted_BPT       d_BPT')
for panel in ('transfer','original'):
    for age in ('0','32','96','256'):
        for label,seeds in [('46211',[46211]),('46212',[46212]),('pooled',list(pins))]:
            row=[]
            for bucket,n in zip(('arg_bits','other_bits'),den[panel][::2]):
                a,b=(sum(data[s]['runs'][age][arm][panel][bucket] for s in seeds)/(len(seeds)*n) for arm in ('aligned','shift'))
                row.extend((a,b,b-a))
            print(f'{panel:8} {age:>4} {label:>8} |'+''.join(f' {v:11.7f}' for v in row[:3])+' |'+''.join(f' {v:11.7f}' for v in row[3:]))
