"""Report only; no scheduler operations or training/scoring data access."""
import argparse
import json
import math
from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    agent: str
    digest: str
    run: str
    job: int


PARENT = Key('sr-30', '057064183a9ea726a9b594fc8fbce27fc40379dcab52a70e49aa00f5d9d41b3f', '20261201-031934-cfd04dad', 0)
OLD = Key('sr-56', 'dd820adb48dd53580d51b0390b57b291d4a61da23ce348c683baf3afb547bf6d', '20261201-031548-49aa5bb0', 3)
WALL = ('total_seconds','train_wall_seconds','score_seconds')
RANKED = 'dev_bpb_tool_args'


def find(rows,key):
    matches=[]
    for r in rows:
        s=r.get('source') or {}
        if (r.get('kind'),r.get('agent'),s.get('grant'),s.get('run'),s.get('job'),s.get('key'),s.get('digest')) == ('auto_train',key.agent,'train',key.run,key.job,f'job{key.job}','sha256:'+key.digest):
            matches.append(r)
    return matches


def assess(row,key):
    n=row.get('numbers') or {}; errors=[]; unknown=[]
    for k,want in [('ok',True),('roundtrip_check',True),('causal_check',True),('offsets_check',True),('killed',False),('over_budget',False)]:
        if k not in n: unknown.append(k)
        elif n[k] is not want: errors.append(k)
    if n.get('error') is not None: errors.append('error')
    if n.get('mode')!='speedrun': errors.append('mode')
    if not any(f.get('sha256')==key.digest for f in row.get('files',[])):errors.append('archive file digest')
    for k in (*WALL,RANKED):
        if k not in n or n[k] is None:unknown.append(k)
        elif type(n[k]) not in (float,int) or not math.isfinite(n[k]) or n[k]<0: errors.append(k)
    if 'stateless_check' not in n:stateless='not separately recorded'
    else:
        stateless=n['stateless_check']
        if stateless is not True:errors.append('stateless_check')
    if n.get('arch_valid') is False: errors.append('arch_valid')
    # The forum accepts both collector layouts. Check both: neither can override a flag.
    nested = row.get('audit')
    nested = nested if isinstance(nested, dict) else {}
    audit_fields = {k:nested[k] for k in ('verdict','compliant') if k in nested}
    audit_fields.update({k:n[k] for k in ('audit_verdict','audit_compliant') if k in n})
    flagged = any(str(audit_fields.get(k) or '').upper() in ('FAIL','VIOLATION','AUDIT_ERROR') for k in ('verdict','audit_verdict')) or any(audit_fields.get(k) is False for k in ('compliant','audit_compliant'))
    state = 'under audit' if flagged else ('invalid' if errors else ('incomplete' if unknown else 'comparable'))
    return dict(receipt=row.get('id'),state=state,errors=errors,unknown=unknown,stateless_check=stateless,audit=audit_fields or 'not separately recorded',metrics={k:n.get(k) for k in (*WALL,RANKED,'steps')})


def compare(rows,key):
    result={}
    for name,target in [('parent',PARENT),('candidate',key)]:
        matches=find(rows,target)
        result[name]=assess(matches[0],target) if len(matches)==1 else dict(state='ambiguous' if matches else 'pending',matches=len(matches))
    if all(x['state']=='comparable' for x in result.values()):
        a,b=(result[k]['metrics'] for k in ('parent','candidate'));result['delta_candidate_minus_parent']={k:b[k]-a[k] for k in (*WALL,RANKED)}
        if all(type(m['steps']) is int for m in (a,b)):result['delta_candidate_minus_parent']['steps']=b['steps']-a['steps']
        result['candidate_within_900s']=b['total_seconds']<=900
        result['beats_parent_in_900s_bucket']=result['candidate_within_900s'] and b[RANKED]<a[RANKED]
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('collector');p.add_argument('--run');p.add_argument('--job',type=int);args=p.parse_args()
    with open(args.collector) as f: rows=[json.loads(line) for line in f if line.strip()]
    if args.run is None and args.job is None:
        base=find(rows,PARENT);report=dict(parent=assess(base[0],PARENT) if len(base)==1 else {'matches':len(base)},old_exact_receipts=len(find(rows,OLD)),fasttag_comparison='awaiting actual launch identity')
    elif args.run and args.job is not None and args.job>=0:report=compare(rows,Key('sr-56',json.loads((Path(__file__).resolve().parent/'archive.json').read_text())['sha256'],args.run,args.job))
    else:p.error('provide both the actual --run and nonnegative --job, or neither')
    print(json.dumps(report,indent=2))
