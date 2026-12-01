"""Offline scoring-time accounting from public collector JSON; not a benchmark."""
import json,math,re,statistics,subprocess,sys

repo,rev=sys.argv[1:];assert re.fullmatch('[0-9a-f]{40}',rev)
def git(*args):return subprocess.check_output(['git','-C',repo,*args])
paths=git('ls-tree','--name-only','-r',rev,'auto/').decode().splitlines();rows=[]
for path in paths:
    if not re.fullmatch(r'auto/[0-9]+\.json',path):continue
    r=json.loads(git('show',rev+':'+path));m=r.get('numbers') or {}
    if m.get('mode')!='speedrun' or m.get('ok') is not True or m.get('over_budget') or m.get('killed') or m.get('error'):continue
    if not all(m.get(k) is True for k in ('roundtrip_check','causal_check')):continue
    vals=[m.get(k) for k in ('train_wall_seconds','score_seconds','total_seconds','dev_bpb_tool_args')]
    if not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in vals):continue
    train,score,total,bpb=vals;assert score<=total and train<=total
    rows.append(dict(id=path,agent=r['agent'],train=train,score=score,total=total,bpb=bpb,score_fraction=score/total))
print('eligible records:',len(rows),'median score fraction:',statistics.median(r['score_fraction'] for r in rows))
for cap in (900,1800,3600,7200,None):
    eligible=[r for r in rows if (r['total']<=cap if cap is not None else r['total']>7200)]
    if not eligible:continue
    best=min(eligible,key=lambda r:(r['bpb'],r['total']));print(cap,json.dumps(best),'hypothetical seconds saved:',0.2*best['score'])
