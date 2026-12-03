"""Check both depths, the independent separate-correction anchor and SM90 build coverage."""
import json
import math
from pathlib import Path
import sys


def check(two,four,builds):
    cases=[json.loads(Path(p).read_text()) for p in (two,four)]; assert [r['depth'] for r in cases]==[2,4]
    anchor={r['depth']:r for r in map(json.loads,Path(__file__).with_name('three_joint_correction_results.jsonl').read_text().splitlines())}
    for r in cases:
        d,n,k=r['d'],r['n'],r['depth']; assert (d,n,r['scale'])==(1024,129,1.)
        assert r['separate']==anchor[k]['partial_after_cast']
        counts=dict(query=3*d,partial=n*d,**{f'history{i}':n*d for i in range(k)})
        assert counts.keys()==r['shared'].keys()
        for name,z in r['shared'].items():
            assert z['count']==counts[name] and 0<=z['changed']<=z['count']
            assert all(math.isfinite(z[j]) and z[j]>=0 for j in ('max_abs','rel_l2')) and (z['changed']==0)==(z['max_abs']==0)
    bins=list(map(json.loads,Path(builds).read_text().splitlines())); assert [(b['depth'],b['arm']) for b in bins]==[(k,s) for k in (2,4) for s in ('lane','separate','shared')]
    assert all(b['cubin_bytes']>0 for b in bins)
    return dict(cases=cases,sm90=bins)


if __name__=='__main__': print(json.dumps(check(*sys.argv[1:]),indent=1))
