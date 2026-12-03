"""Independent dense-prefix oracle, then replay per-session algebra and denominators."""
import hashlib,itertools,json,math,runpy
from pathlib import Path

root=Path(__file__).resolve().parent; base=runpy.run_path(str(root/'base.py')); scores=base['scores']; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def dense(prefix,v,eos):
    h=prefix[1+max((i for i,x in enumerate(prefix) if x==eos),default=-1):]; n=len(h)
    uni=[(h.count(y)+1/v)/(n+1) for y in range(v)]; p=uni.copy()
    for k in (1,2,4,8):
        if k>n:continue
        ys=[h[j] for j in range(k,n) if h[j-k:j]==h[-k:]]
        p=[(ys.count(y)+4*q)/(len(ys)+4) for y,q in enumerate(p)]
    assert math.isclose(sum(p),1.) and math.isclose(sum(uni),1.);return uni,p

v=4;eos=3;cases=0
for n in range(1,8):
    for row in itertools.product((0,1,eos),repeat=n):
        uni,p=dense(row,v,eos)
        for y in range(v):
            # Arbitrary earlier scoring targets, never used to update state.
            got=list(scores(row,[2]*(n-1)+[y],eos,v))[-1]
            assert math.isclose(got[0],uni[y]) and math.isclose(got[1],p[y]);cases+=1
for row in [(0,1,2,0,1,2,0,1,2)*4,(2,)*20,(3,)*20]:
    for y in range(v):
        got=list(scores(row,[y]*len(row),eos,v))[-1];uni,p=dense(row,v,eos);assert math.isclose(p[y],got[1]) and math.isclose(uni[y],got[0]);cases+=1
print('Two causal bases match independent normalized dense-prefix oracles on',cases,'queries.')
r=json.loads((root/'countbase.json').read_bytes()); ref=json.loads((root/'counts.json').read_bytes());assert r['source_sha']==sha(root/'countbase.py') and r['base_sha']==sha(root/'base.py') and len(r['docs'])==len(ref['docs'])==24
for j,(key,denkey) in enumerate((('arg','arg_bytes'),('other','other_targets'))):
    for b,name in enumerate(('unigram','suffix')):
        parts=[]; den=0;wins=ties=0
        for d,q in zip(r['docs'],ref['docs'],strict=True):
            assert d[denkey]==q[denkey]; den+=d[denkey]; raw,orig,split,new,old,neither=d['bits'][j][b]; latest_ct,older_ct,_=q[key]; assert all(math.isfinite(x) for x in (raw,orig,split,new,old,neither))
            assert min(raw,orig,split)>0 and 0<=new<=latest_ct+1e-6 and old<=-older_ct*math.log2(9/8)+1e-6 and neither==0
            assert math.isclose(split-orig,new+old,abs_tol=1e-7);wins+=split<orig-1e-9; ties+=abs(split-orig)<=1e-9;parts.append(d['bits'][j][b]);
        a,o,s,h,g,_=map(sum,zip(*parts));print(key,name,'raw/latest/split',*(f'{x/den:.8f}' for x in (a,o,s)),'delta',f'{(s-o)/den:+.8f}','wins/ties/losses',wins,ties,24-wins-ties,'latest cost/older gain bits',f'{h:.2f}',f'{g:.2f}')
