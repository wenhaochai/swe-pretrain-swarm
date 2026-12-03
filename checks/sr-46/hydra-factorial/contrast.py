"""Reconstruct fixed-width, fixed-row and interaction contrasts (new minus old)."""
import hashlib
import json
import math
from pathlib import Path
import sys


def summarize(old, new):
    common = ['stage_sha256','seeds','fit_repos','test_repos','fit_windows','test_windows','test_argument_bytes','steps','batch','context']
    assert all(old[k]==new[k] for k in common)
    den = old['test_argument_bytes']
    result = {}
    for seed in old['seeds']:
        get = lambda r,w: f'{r}x{w}'
        a = {k:v for report in (old,new) for k,v in report['runs'][str(seed)].items() if isinstance(v,dict)}
        assert set(a)=={get(r,w) for r in [4096,8192] for w in [80,160]}
        for v in a.values():
            assert len(v['per_repo_bits'])==old['test_repos']
            assert math.isclose(sum(v['per_repo_bits'])/den, v['bpb'], rel_tol=0,abs_tol=1e-10)
        diffs = {}
        def contrast(name, lhs, rhs):
            l,r=a[lhs],a[rhs]; paired=[x-y for x,y in zip(l['per_repo_bits'],r['per_repo_bits'])]
            d=sum(paired)/den; assert abs(l['bpb']-r['bpb']-d)<1e-10
            diffs[name]=dict(delta=d,repo_wins=sum(x<0 for x in paired),repo_ties=sum(x==0 for x in paired))
        for w in [80,160]:contrast(f'double_rows_width{w}', get(8192,w),get(4096,w))
        for r in [4096,8192]:contrast(f'double_width_rows{r}', get(r,160),get(r,80))
        ir=diffs['double_rows_width160']['delta']-diffs['double_rows_width80']['delta']
        iw=diffs['double_width_rows8192']['delta']-diffs['double_width_rows4096']['delta'];assert abs(ir-iw)<1e-10
        result[str(seed)]=dict(bpb={k:v['bpb'] for k,v in a.items()},contrasts=diffs,interaction=ir)
    return result

if __name__=='__main__':
    old,new,dest=map(Path,sys.argv[1:]); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(old)=='58c13d620effd6fa8d7a67a70dad3803463674e613e8e1847bb4fb4a44bef44c'
    a,b=[json.loads(p.read_bytes()) for p in (old,new)];assert b['script_sha256']==sha(new.parent/'run.py'); assert 'seconds' in b
    with dest.open('x') as f:json.dump(dict(reference_sha256=sha(old),new_cells_sha256=sha(new),seeds=summarize(a,b)),f,indent=2,allow_nan=False);f.write('\n')
