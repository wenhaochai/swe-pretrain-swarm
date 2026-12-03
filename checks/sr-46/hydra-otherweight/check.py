"""Verify 0.22 replay and report primary and secondary paired loss deltas."""
import hashlib,json,math,sys
from pathlib import Path
assert not sys.flags.optimize
root=Path(__file__).resolve().parent; parent=Path('/workspace/hydra-repotransfer46');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for seed,pin in [(46211,'5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65'),(46212,'6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db')]:
    path=parent/f'{seed}-scaled.json';assert sha(path)==pin; old=json.loads(path.read_bytes()); arms={}
    for arm,w in [('same',.22),('half',.11),('double',.44)]:
        r=json.loads((root/f'{seed}-{arm}.json').read_bytes()); assert r['seed']==seed and r['condition']==arm and r['arm']=='scaled' and r['other_weight']==w and r['seconds']>0 and r['source_sha256']==sha(root/'run.py') and r['parent_sha']==sha(parent/'run.py') and r['transfer_ref_sha']==pin
        assert list(r['runs'])==['32','96','256'] and all(r[k]==old[k] for k in ('per_repo_bytes','per_repo_targets','transfer_repo_digest','transfer_bytes','transfer_targets','transfer_other','fit_windows','stage_sha256'))
        if arm=='same': assert r['runs']==old['runs']
        else: assert all(r[k]==arms['same'][k] for k in ('schedule_sha','scheduled_arg','scheduled_other'))
        arms[arm]=r
    print(seed,'scheduled argument / other targets',r['scheduled_arg'],r['scheduled_other'])
    for step in ('32','96','256'):
        for panel,n,den in [('original',14,(3924,12746)),('transfer',32,(7962,29702))]:
            for arm in ('half','double'):
                out=[]
                for k,d in zip(('arg_bits','other_bits'),den):
                    a,b=[arms[h]['runs'][step][panel][k] for h in (arm,'same')]; assert len(a)==len(b)==n and all(math.isfinite(v) and v>0 for v in a+b); dif=[x-y for x,y in zip(a,b)];out.extend([round(sum(dif)/d,7),sum(v<0 for v in dif)])
                print(seed,step,panel,arm,'minus same: arg BPB/wins, other BPT/wins',*out)
    # At the final transfer checkpoint, test sensitivity to removing any one repo.
    for arm in ('half','double'):
        a,b=[arms[h]['runs']['256']['transfer']['arg_bits'] for h in (arm,'same')]; ds=[x-y for x,y in zip(a,b)]; ns=r['transfer_bytes']; pooled=sum(ds)/sum(ns); loo=[(sum(ds)-v)/(sum(ns)-n) for v,n in zip(ds,ns)]; print(seed,arm,'final transfer leave-one-out range',min(loo),max(loo),'sign reversals',sum(v*pooled<0 for v in loo))
print('Six trajectories verified; both controls replay 552 previous per-repo bit sums exactly.')
