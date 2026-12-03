"""Verify locked controls, fit denominators, completion, and paired rates."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent; parent=Path('/workspace/hydra-memoryage46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert not sys.flags.optimize
pins={'46211-learned':'411f6303754e7c840ad2285009f60c1c2e30ebf696eab234c33b9b245a748ca2','46211-zero':'69031dc017d176c59d72cb3a7d4a072f2101898fd33f9de2823f5469b9803206','46211-absent':'bf206549466ea7a2b39b6b4572dc7f4f9e5ccacf09bc071b5249bfd352419feb','46212-learned':'b683f22a3278ccb05c661b8ac63e5478b7585534b9f04ae96c8189dba2630032','46212-zero':'e3c4ef065d13b6c0dc9226420a9f8c77420f1a4d8b2fce0052b5e98b2cca9980','46212-absent':'747e2a13170ac1bea31f4c8d3c2e9651915bb1d7c79af0195b838c301079185c'}
for seed in (46211,46212):
    fixed=json.loads((root/f'{seed}.json').read_bytes()); assert fixed['arm']=='fixed' and fixed['seed']==seed and fixed['seconds']>0 and fixed['source_sha256']==sha(root/'run.py') and fixed['setup_sha']==sha(parent/'run.py'); assert fixed['table_params']==653440 and fixed['projection_params']==5120 and len(set(fixed['table_init_sha']))==4
    assert list(fixed['runs'])==['32','96','256']; arms={'fixed':fixed};
    for name in ('learned','zero','absent'):
        k=f'{seed}-{name}'; p=parent/(k+'.json'); assert sha(p)==pins[k]; arms[name]=json.loads(p.read_bytes()); assert all(arms[name][z]==fixed[z] for z in ('stage_sha256','per_repo_bytes','per_repo_targets','other_tokens','archive_sha'))
    den=[sum(fixed[k]) for k in ('per_repo_bytes','other_tokens')]; assert den==[3924,12746]
    for st in fixed['runs']:
        for right in ('learned','zero','absent'):
            row=[]
            for bucket,n in zip(('arg_bits','other_bits'),den):
                a=fixed['runs'][st]['native'][bucket]; b=arms[right]['runs'][st]['native'][bucket]; assert len(a)==len(b)==14 and all(math.isfinite(v) and v>0 for v in a+b); ds=[x-y for x,y in zip(a,b)]; row.extend([round(sum(ds)/n,7),sum(x<0 for x in ds)])
            print(seed,st,'fixed minus',right,'arg BPB/wins, other BPT/wins',*row)
