"""Synthetic schema fixtures only. Historical sr-50 evidence must be rejected unchanged."""
import copy,json,runpy,sys
from pathlib import Path
m=runpy.run_path(str(Path(__file__).with_name('audit.py')));validate=m['validate'];compare=m['compare']; rows=list(map(json.loads,open('/shared/nanotb/index.jsonl'))); hist=json.load(open('/workspace/sr50-job1-terminal.json'));r=next(r for r in rows if r['id']=='nanotb/426');assert r['source']['run']==m['RUN'] and 'sha256:'+hist['returned']['submission_sha256']==r['source']['digest']
checks=[]
def reject(label,f):
    try:f()
    except ValueError:checks.append(label);return
    raise AssertionError('accepted '+label)
reject('historical run',lambda:validate('control',dict(kind='call',job=1),hist,rows))
def fixture(arm,job):
    sha=m['ARMS'][arm];receipt=dict(kind='call',job=job);d={k:v for k,v in hist['returned'].items() if 'log' not in k};d.update(submission_sha256=sha,budget_seconds=900,budget_declared=True,dev_bpb_tool_args=.3 if arm=='control' else .29,total_seconds=890,score_seconds=40,train_wall_seconds=850);s=dict(kind='status',job=job,state='completed',returned=d);n={k:v for k,v in d.items() if k not in ('seeds','submission_sha256')};n.update(steps=700,offsets_check=True,stateless_check=True,test_time_adaptation=False); row=dict(id='synthetic',kind='auto_train',agent='sr-50',files=[dict(sha256=sha)],source=dict(run=m['RUN'],job=job,grant='train',digest='sha256:'+sha),numbers=n);d['seeds']=copy.deepcopy(hist['returned']['seeds']); detail=d['seeds']['0'];detail.update({k:n[k] for k in detail.keys() & n.keys()});return receipt,s,[row]
a=fixture('control',100001);b=fixture('bytejoin',100002); c=validate('control',*a);t=validate('bytejoin',*b); assert abs(compare(c,t)['dev_bpb_tool_args']+.01)<1e-12
for field,bad in [('dev_bpb_tool_args',float('nan')),('dev_bpb_tool_args',None),('budget_seconds',3600),('over_budget',True),('ok',False),('budget_declared',False),('roundtrip_check',False),('causal_check',False),('error','failure'),('killed',True),('total_seconds',901),('score_seconds',0),('test_time_adaptation',True),('offsets_check',False),('stateless_check',False),('steps',0)]:
    q,s,rs=copy.deepcopy(a);rs[0]['numbers'][field]=bad
    if field in s['returned']:s['returned'][field]=bad
    reject('bad '+field,lambda:validate('control',q,s,rs))
for path,bad in [(('agent',),'sr-other'),(('source','run'),'other'),(('source','digest'),'wrong'),(('files',0,'sha256'),'wrong'),(('numbers','dev_bpb_tool_args'),.31)]:
    q,s,rs=copy.deepcopy(a);obj=rs[0]
    for k in path[:-1]:obj=obj[k]
    obj[path[-1]]=bad;reject('wrong '+str(path),lambda:validate('control',q,s,rs))
reject('no index row',lambda:validate('control',*a[:2],[]));reject('duplicate row',lambda:validate('control',*a[:2],a[2]*2));reject('swapped status',lambda:validate('control',a[0],b[1],a[2]));reject('pending',lambda:validate('control',a[0],dict(a[1],state='queued'),a[2]));reject('seed mismatch',lambda:compare(c,dict(t,seed='1')));reject('wrong order',lambda:compare(c,dict(t,job=c['job'])));reject('wrong direct sha',lambda:validate('bytejoin',*a));print('Matched synthetic pair passed;',len(checks),'negative cases passed. Historical /426 rejected. No v2 results evaluated.')
