"""Check per-repository replay, denominators and signed contrasts on S2."""
from pathlib import Path
import hashlib,json,math,sys
root=Path(__file__).resolve().parent;refpath=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r=json.loads((root/'result.json').read_bytes());ref=json.loads(refpath.read_bytes())
assert r['seconds']>0 and r['source_sha256']==sha(root/'run.py') and r['reference_sha256']==sha(refpath) and r['stage_sha256']==ref['stage_sha256'] and r['per_repo_bytes']==ref['per_repo_bytes'] and r['per_repo_targets']==ref['per_repo_targets']
assert sum(r['per_repo_targets'])==1562 and sum(r['per_repo_bytes'])==3924 and len(r['other_tokens'])==14 and sum(r['other_tokens'])==12746 and r['cal_windows']==128 and r['cal_lex']==128*158 and 0<r['cal_arg']<r['cal_lex'];assert r['seeds']==ref['seeds'] and set(r['runs'])==set(map(str,r['seeds']))
for seed in r['seeds']:
    cell=r['runs'][str(seed)]; assert abs(cell['expected_total']-r['cal_arg'])<1e-8
    a=cell['raw']['arg_bits'];assert max(abs(x-y) for x,y in zip(a,ref['runs'][str(seed)]['4096']['per_repo_bits']))<1e-9
    for k in ('raw','matched_prior','residual'):
        v=cell[k];assert all(len(v[f])==14 and all(math.isfinite(x) and x>0 for x in v[f]) for f in ('arg_bits','other_bits'));print(seed,k,sum(v['arg_bits'])/3924,sum(v['other_bits'])/12746)
    for k,l in [('residual','raw'),('matched_prior','raw'),('residual','matched_prior')]:
        out=[]
        for f,den in [('arg_bits',3924),('other_bits',12746)]:
            ds=[x-y for x,y in zip(cell[k][f],cell[l][f])];out.append((sum(ds)/den,sum(x<0 for x in ds)))
        print(seed,k,'minus',l,out)
    for f,den in [('arg_bits',r['per_repo_bytes']),('other_bits',r['other_tokens'])]:
        z=[p-q for p,q in zip(cell['residual'][f],cell['matched_prior'][f])];leave=[(sum(z)-v)/(sum(den)-n) for v,n in zip(z,den)];print(seed,f,'leave-one-repo-out range, residual minus matched prior',min(leave),max(leave))
