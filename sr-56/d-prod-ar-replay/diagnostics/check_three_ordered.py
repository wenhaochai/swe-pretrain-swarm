"""Require matching independent control evidence before summarizing the ordered grid."""
import json
import math
from pathlib import Path
import sys


def load(path): return [json.loads(s) for s in Path(path).read_text().splitlines()]


def check(two,four,builds):
    root=Path(__file__).resolve().parent
    idx=lambda path:{(r['depth'],r['scale']):r for r in load(root/path)}
    consumers=idx('three_mix_consumer_results.jsonl'); vjps=idx('three_mix_vjp_results.jsonl'); cases=load(two)+load(four)
    assert [(r['depth'],r['scale']) for r in cases]==[(k,s) for k in (2,4) for s in (0.,1.)]
    for r in cases:
        n=r['n']; d=r['d']; k=r['depth']; assert (n,d)==(129,1024); key=(k,r['scale']); ctrl=r['control']
        counts=dict(r=n,probs=3*n*(k+1),query=3*d,partial=n*d,**{x:n*d for x in [*[f'out{i}' for i in range(3)],*[f'bf16_{i}' for i in range(3)],*[f'history{i}' for i in range(k)]]})
        for i,tag in enumerate('qkv'):
            assert ctrl[f'out{i}']==consumers[key]['qkv'][i]['raw']==vjps[key]['stats']['out_'+tag]
            assert ctrl[f'bf16_{i}']==consumers[key]['qkv'][i]['bf16']
        for name in ['query','partial',*[f'history{i}' for i in range(k)]]: assert ctrl[name]==vjps[key]['stats'][name]
        for arm in [ctrl,r['ordered']]:
            assert arm.keys()==counts.keys()
            for name,z in arm.items():
                assert z['count']==counts[name] and 0<=z['changed']<=z['count']
                assert all(math.isfinite(z[f]) and z[f]>=0 for f in ('max_abs','rel_l2'))
                assert (z['changed']==0)==(z['max_abs']==0)
    builds=load(builds); assert [(r['depth'],r['kernel']) for r in builds]==[(k,s) for k in (2,4) for s in ('_ar_nq_fwd_kernel','_ar3_ordered_fwd')]
    assert all(r['cubin_bytes']>0 and r['rows']>0 for r in builds)
    return dict(cases=cases,sm90=builds)


if __name__=='__main__': print(json.dumps(check(*sys.argv[1:]),indent=1))
