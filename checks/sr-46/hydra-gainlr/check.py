"""Check both saved gain-LR trajectories and the authenticated historical controls."""
import hashlib
import json
import math
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
B=D.parent/'hydra-bigradius-replay46'
S=D.parent/'hydra-headradius46'
SEEDS=(46211,46212)
BIG=('dc6d0104f0babf59d464ccbe1739abc49cf13cb2f7dd2a95bfbef512b2f7c840','57ea64ae78e8ab6374c91f6af74ce6604ea86a017948c4676e09dbdfde82e14e')
STD=('be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35','64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d')
DEN={'transfer':(32,7962,3002,29702),'original':(14,3924,1562,12746)}
AGES=(0,32,96,256)
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p: json.loads(p.read_bytes())

def verify():
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
    assert sha(D/'run.py')=='9ad6e6ec17e26d7541aa513f305a43228733683d8c6839762eeda13ea2aa6890'
    runs={}; denominators={}
    for seed,dh,db in zip(SEEDS,STD,BIG,strict=True):
        f=f'{seed}.json'; assert sha(S/f)==dh and sha(B/f)==db
        new,standard,big=load(D/f),load(S/f),load(B/f)
        for k in ('seed','schedule','counts','archive','half','prod','cpu','dev_events'):
            assert new[k]==standard[k]==big[k],k
        assert new['seed']==seed and new['control']==dh and new['dev_events']==0 and 0<new['seconds']<math.inf
        assert new['runner']=='6e4778b891644ec6f302c4699c7cf00c9b2e17737750cccb822ad5a5eef55fe7'
        assert set(new['arms'])=={'gainlr'}; n=new['arms']['gainlr']; s=standard['arms']['full']; b=big['arms']['big']
        assert set(n)==set(map(str,AGES)); assert n['0']['radius']==s['0']['radius']==b['0']['radius']/2
        assert n['0']['gain_rms']==1 and n['0']['scores']==s['0']['scores']==b['0']['scores']
        for t in AGES:
            i=str(t); row=n[i]; snap=load(D/f'{seed}.age{t}.json'); assert snap==dict(seed=seed,runner=new['runner'],age=t,row=row,counts=new['counts'],schedule=new['schedule'])
            assert all(math.isfinite(v) for k,v in row.items() if k!='scores'); assert row['gain_rms']>0 and row['probe_logit_rms']>0
            assert 0<=row['rest_clip_count']<=t and 0<=row['head_clip_count']<=t
            assert abs(row['radius']/n['0']['radius']-1)<=row['max_radius_drift']+1e-14 and row['max_radius_drift']<1e-5 and row['max_formula_rel_step_error']<2e-5
            assert set(row['scores'])==set(DEN)
            for panel,(num,*tot) in DEN.items():
                counts=new['counts'][panel]; assert len(counts)==num and list(map(sum,zip(*counts)))==tot and denominators.setdefault(panel,counts)==counts
                assert set(row['scores'][panel])=={'arg_bits','other_bits'}
                for k in ('arg_bits','other_bits'):
                    z=[a[i]['scores'][panel][k] for a in (n,s,b)]; assert all(len(v)==num and all(0<x<math.inf for x in v) for v in z); runs[seed,t,panel,k]=z
    print('panel age seed bucket | gainLR standard big | gainLR-standard W/T/L | gainLR-big W/T/L')
    for p,(num,nb,_,nt) in DEN.items():
        for t in AGES:
            for seeds in [(SEEDS[0],),(SEEDS[1],),SEEDS]:
                for k,den in [('arg_bits',nb),('other_bits',nt)]:
                    rows=[[sum(runs[s,t,p,k][a][j] for s in seeds) for j in range(num)] for a in range(3)]
                    rates=[sum(x)/(den*len(seeds)) for x in rows]; cells=[]
                    for q in (1,2):
                        delta=[a-b for a,b in zip(rows[0],rows[q],strict=True)]; cells.append(f'{rates[0]-rates[q]:+.7f} '+ '/'.join(str(v) for v in [sum(x<0 for x in delta),sum(x==0 for x in delta),sum(x>0 for x in delta)]))
                    print(p,t,'pooled' if len(seeds)==2 else seeds[0],k,'|',*(f'{v:.7f}' for v in rates),'|',' | '.join(cells))
if __name__=='__main__': verify()
