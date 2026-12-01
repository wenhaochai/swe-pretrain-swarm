import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exposure import exposure

receipt, replay = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert receipt['agent']=='sr-30' and receipt['source']==dict(agent_kind='claude',digest='sha256:057064183a9ea726a9b594fc8fbce27fc40379dcab52a70e49aa00f5d9d41b3f',grant='train',job=0,key='job0',run='20261201-031934-cfd04dad')
# From sr-30 #4d468e5, opening comment. Collector confirms total steps only.
stages = [dict(T=t,B=b,steps=s) for t,b,s in [(16384,16,822),(32768,8,1920),(32768,16,612)]]
parent = exposure(stages, steps=receipt['numbers']['steps'])
assert parent['exposure']==1039663104
rows = []
for r in replay['rows']:
    a,b=[exposure(m['stage'],steps=len(m['losses']),total_tokens=m['tokens']) for m in r['arms']]
    assert a==b and a['exposure']==3584; rows.append(dict(seed=r['seed'],result=a))
assert len(rows)==2
for st,kw in [([],{}), (stages[:-1],dict(steps=3354)), (stages,dict(total_tokens=1040000000)), ([dict(T=2,B=True,steps=1)],{}),([dict(T=2,B=1,steps=-1)],{}),([dict(stage=2,T=1,B=2,steps=1)],{})]:
    try: exposure(st,**kw)
    except ValueError: pass
    else: raise AssertionError('accepted inconsistent stage record')
# The same step count can describe different token exposure even at identical shapes.
shifted=[dict(r) for r in stages]; shifted[1]['steps']-=1; shifted[2]['steps']+=1
moved=exposure(shifted,steps=3354)['exposure']-parent['exposure']; assert moved==262144
print(json.dumps(dict(parent=parent,replays=rows,one_step_moved_S2_to_S3=moved,negative_checks=6),indent=2))
