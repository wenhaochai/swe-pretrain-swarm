"""Verify provenance, per-repo denominators and raw sums; print paired scores."""
import hashlib
import json
import math
import sys
from pathlib import Path

assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize and len(sys.argv)<=2
here=Path(__file__).resolve().parent; ws=here.parent; results=Path(sys.argv[1]) if len(sys.argv)==2 else here
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(path,digest):
    assert sha(path)==digest,path
    return json.loads(path.read_bytes())
pins={46211:('5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65','32b51791780b65a3e86fa34c77798a26ba0339f7bc98752a4d8fa6dd6ac8746a','d39f3365561a31eba2ea13ceeec0b71267dc881bc36912ada9188b73b4c5dab9'),46212:('6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db','34e273231d9c845010a70dc400877347fc5be09888cf7433161f696942107a5f','9d6d6d4d125d37090aa1bf32dd73a96b586675a1bbc73e4920251582e9b31f9e')}
orig=load(ws/'hydra-rescal46/result.json','5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38')
ages=('0','32','96','256'); sizes={'transfer':32,'original':14}; buckets=('arg_bits','other_bits'); den={'transfer':[7962,3002,29702],'original':[3924,1562,12746]}; A={}; H={}; repos={}
for s,(ap,zp,hp) in pins.items():
    a=load(ws/'hydra-repotransfer46'/f'{s}-scaled.json',ap); z=load(ws/'hydra-headshift46'/f'{s}.json',zp)
    h=json.loads((results/f'{s}.json').read_bytes()); assert h['archive']==z['archive']==ap and h['zero_archive']==zp
    assert h['runner']==sha(here/'run.py')=='1c3256727c4db41379d1d87693452f0189e43d7b6c186e64c775f46233b1a8ef'
    assert h['cpu']==z['cpu']=={46211:34,46212:35}[s] and h['init_probe_tokens']==320 and h['seconds']>0 and h['dev_events']==z['dev_events']==0
    assert h['seed']==z['seed']==a['seed']==s and a['arm']=='scaled' and z['denominators']==den and tuple(h['runs'])==ages
    assert hashlib.sha256(json.dumps(h['runs'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==hp
    counts={'transfer':[a[k] for k in ('transfer_bytes','transfer_targets','transfer_other')],'original':[a['per_repo_bytes'],a['per_repo_targets'],orig['other_tokens']]}
    for p,n in sizes.items():
        assert h['counts'][p]==[list(c) for c in zip(*counts[p],strict=True)] and len(h['counts'][p])==n
        assert list(map(sum,counts[p]))==den[p] and all(min(row)>0 for row in counts[p])
    for t in ages:
        assert set(h['runs'][t])==set(sizes)
        for p,n in sizes.items():
            assert set(h['runs'][t][p])==set(buckets)
            for k in buckets:
                key=s,t,p,k; vals=h['runs'][t][p][k]; assert len(vals)==n and all(math.isfinite(v) and v>0 for v in vals)
                H[key]=sum(vals); A[key]=z['runs'][t]['aligned'][p][k]
                if t!='0':
                    ctrl=a['runs'][t][p][k]; assert len(ctrl)==n and all(math.isfinite(v) and v>0 for v in ctrl) and sum(ctrl)==A[key]
                    A[key]=sum(ctrl)
                    if t=='256': repos[s,p,k]=[v-c for v,c in zip(vals,ctrl,strict=True)]
print('Raw scores; aligned is archived, half fresh. Deltas = half minus aligned. W/T/L counts favor half when lower.')
print('panel    step  seed    | aligned BPB    half BPB       delta | aligned BPT    half BPT       delta | step 256 W/T/L (arg, other)')
for p in sizes:
    for t in ages:
        for label,ss in [('46211',[46211]),('46212',[46212]),('pooled',list(pins))]:
            row=[]; wins=[]
            for k,d in zip(buckets,den[p][::2]):
                a,h=[sum(source[s,t,p,k] for s in ss)/(len(ss)*d) for source in (A,H)]; row.extend((a,h,h-a))
                if t=='256':
                    dif=list(map(sum,zip(*(repos[s,p,k] for s in ss),strict=True))); wins.append('/'.join(str(sum(pred(v) for v in dif)) for pred in (lambda v:v<0,lambda v:v==0,lambda v:v>0)))
            print(f'{p:8} {t:>4} {label:>6} |'+''.join(f' {v:11.7f}' for v in row[:3])+' |'+''.join(f' {v:11.7f}' for v in row[3:])+' | '+' '.join(wins))
