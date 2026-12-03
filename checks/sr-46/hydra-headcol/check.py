"""Verify archive and new score provenance, then compute pooled rates and repo signs."""
import hashlib
import json
import math
import sys
from pathlib import Path

if not sys.flags.isolated or not sys.flags.dont_write_bytecode or sys.flags.optimize:
    raise SystemExit('run with python3 -IB, without -O')
assert len(sys.argv)<=2
home=Path(__file__).resolve().parent; ws=home.parent
results=Path(sys.argv[1]) if len(sys.argv)==2 else home
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_bytes())
seeds=(46211,46212); ages=('0','32','96','256'); buckets=('arg_bits','other_bits')
panels={'transfer':(32,7962,3002,29702),'original':(14,3924,1562,12746)}
archive_pin=('5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65','6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db')
shift_pin=('32b51791780b65a3e86fa34c77798a26ba0339f7bc98752a4d8fa6dd6ac8746a','34e273231d9c845010a70dc400877347fc5be09888cf7433161f696942107a5f')
schedule_pin=('d9793c51b7306d728ac485bd272766ccec5c9d5c77f3846ca77baefbba65e214','2729ab1d12c61647859bf5166a6e786a71aea419e0fb4fa2562ad39b22186237')
col={}; aligned={}; zero={}
for i,seed in enumerate(seeds):
    j=load(results/f'{seed}.json'); a=ws/'hydra-repotransfer46'/f'{seed}-scaled.json'; z=ws/'hydra-headshift46'/f'{seed}.json'; prev=ws/'hydra-projrate46'/a.name
    score_pin=('a778c9b0fc323d8371d98c6308ffe684d201bb75746aa8c587c48888326c2bcf','ba62131a6b2643b081036a3f35cd9e0d5c8cbc99de29ab92a56df41b8113d560')[i]
    assert hashlib.sha256(json.dumps(j['runs'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==score_pin
    assert sha(a)==archive_pin[i]==j['archive'] and sha(z)==shift_pin[i]; h=load(a); replay=load(z)
    assert sha(prev)==h['ref_sha'] and sha(ws/'hydra-repotransfer46/run.py')==h['source_sha256']
    assert j['runner']==sha(home/'run.py') and j['framework']==replay['runner']==sha(ws/'hydra-headshift46/run.py') and replay['archive']==j['archive']
    assert j['corpus_sha256']=='64ef9c3b307219403a7b54921744d703206693993f5c915fb191b13221f47a39'
    assert j['cpu']==(25,29)[i] and j['seed']==h['seed']==replay['seed']==seed and h['arm']=='scaled' and j['schedule_sha256']==schedule_pin[i]
    assert j['dev_events']==replay['dev_events']==0 and j['seconds']>0 and j['causal_ages']==[0,32,96,256]
    assert 0<=j['oracle']['max_row_norm_error']<1e-13 and 0<=j['oracle']['max_logit_error']<1e-5
    assert j['transfer_repo_digest']==h['transfer_repo_digest'] and h['fit_windows']==1469 and h['transfer_rows_scanned']==55 and h['old_repos_excluded']==166
    assert set(j['counts'])==set(panels) and set(j['runs'])==set(ages)
    p0=load(prev); aligned[seed]=h['runs']; col[seed]=j['runs']; zero[seed]=replay['runs']['0']['aligned']
    for panel,(n,*den) in panels.items():
        expected=([h['transfer_bytes'],h['transfer_targets'],h['transfer_other']] if panel=='transfer' else [h['per_repo_bytes'],h['per_repo_targets'],p0['other_tokens']]); rows=j['counts'][panel]
        assert len(rows)==n and rows==list(map(list,zip(*expected))) and list(map(sum,expected))==den==replay['denominators'][panel]
        for age in ages:
            assert set(col[seed][age])==set(panels); cell=col[seed][age][panel]; assert set(cell)==set(buckets)
            for b in buckets:
                nums=cell[b]; assert len(nums)==n and all(math.isfinite(v) and v>0 for v in nums)
                if age!='0':
                    control=aligned[seed][age][panel][b]; assert len(control)==n and sum(control)==replay['runs'][age]['aligned'][panel][b]
                    if panel=='original': assert control==p0['runs'][age][b]

print('Raw pooled rates: col minus aligned; negative favors col. Step 0 aligned is archived aggregate only.')
print('panel     age   seed   | arg aligned        col      delta | other aligned        col      delta')
for panel,(_,nb,_,nt) in panels.items():
    for age in ages:
        for group,label in [((seeds[0],),'46211'),((seeds[1],),'46212'),(seeds,'pooled')]:
            line=[]
            for b,n in zip(buckets,(nb,nt)):
                a=sum(zero[s][panel][b] if age=='0' else sum(aligned[s][age][panel][b]) for s in group)/(n*len(group))
                c=sum(sum(col[s][age][panel][b]) for s in group)/(n*len(group)); line.append(f'{a:11.7f} {c:10.7f} {c-a:+10.7f}')
            print(f'{panel:8} {age:>4} {label:>6} | '+' | '.join(line))
print('256 strict W/T/L by repo: fewer / equal / more bits for col; pooled seeds summed within repo first.')
for panel,(n,*_) in panels.items():
    for group,label in [((seeds[0],),'46211'),((seeds[1],),'46212'),(seeds,'pooled')]:
        line=[]
        for b in buckets:
            d=[sum(col[s]['256'][panel][b][i] for s in group)-sum(aligned[s]['256'][panel][b][i] for s in group) for i in range(n)]
            line.append(f'{b}: {sum(v<0 for v in d)}/{sum(v==0 for v in d)}/{sum(v>0 for v in d)}')
        print(panel,label,'  '.join(line))
