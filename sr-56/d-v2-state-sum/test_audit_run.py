"""Synthetic reader fixtures only; no timing or score claims."""
from copy import deepcopy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_run import audit,compare,manifest,SHAPES,PF,MARK

rows=[dict(B=b,T=t,steps=209,step_s=.49999,end_s=round(i*209*.499986,2),tokens_per_s=round(b*t/.499986),stage=i) for i,(b,t) in enumerate(SHAPES,1)]
f=dict(operator=dict(equal=True,checked_per_rank=362496,sum_elements_per_rank=22503424),world=8,device='NVIDIA H100 fixture',stages=[rows]);p=PF+'D=1024 L=12(x1) N_loc=32768 peak_hbm=60.01GiB ckpt=0 split_ckpt=1 dt=1.45s';n=dict(steps=627,total_seconds=3500.01,train_wall_seconds=3449.,score_seconds=51.,dev_bpb_tool_args=.14,test_time_adaptation=False,**dict.fromkeys(('ok','roundtrip_check','causal_check','offsets_check','stateless_check'),True));record=dict(id='synthetic',files_sha256=manifest(False),numbers=n)
def log(p,f):return p+'\n'+MARK+json.dumps(f)
def reject(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError('incorrectly accepted fixture')

x=audit(log(p,f),record);assert x['arm']=='batch' and x['policy']=='off'
for flags,policy in [('1 split_ckpt=1','split'),('1 split_ckpt=0','standard'),('0 split_ckpt=1','off')]:
    y=audit(log(p.replace('0 split_ckpt=1',flags),f),record|dict(files_sha256=manifest(True)));assert y['policy']==policy and compare(y,x)['same_checkpoint_policy']==(policy=='off')
for key,value in [('stage',1),('T',16384),('steps',0),('tokens_per_s',500000),('end_s',110),('step_s',float('nan'))]:
    g=deepcopy(f);g['stages'][0][1][key]=value;reject(audit,log(p,g),record)
for text in [log(p,f)+'\n'+log(p,f),log(p.replace('N_loc=32768','N_loc=16384'),f),log('',f)+'\n'+p,log(p,f|dict(operator=f['operator']|dict(equal=False))),log(p,f|dict(world=1))]:reject(audit,text,record)
for bad in [record|dict(files_sha256={}),record|dict(numbers=n|dict(steps=626)),record|dict(numbers=n|dict(offsets_check=False))]:reject(audit,log(p,f),bad)
reject(compare,x,x)
for changes in [dict(score_seconds=float('nan')),dict(train_wall_seconds=-1),dict(score_seconds=80.)]:reject(audit,log(p,f),record|dict(numbers=n|changes))
y=audit(log(p,f),record|dict(files_sha256=manifest(True),numbers=n|dict(train_wall_seconds=3453.,score_seconds=49.,total_seconds=3502.02)))
delta=compare(x,y)['batch_minus_stock_seconds'];assert delta['train_wall_s']==-4 and delta['score_wall_s']==2 and abs(delta['train_score_gap_s']+.01)<1e-9 and abs(delta['total']+2.01)<1e-9
print('Synthetic audit passed: 3 policies, wall deltas, 18 rejected inputs.')
