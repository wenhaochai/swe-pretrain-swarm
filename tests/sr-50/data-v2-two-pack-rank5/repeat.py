"""Repeat the pinned paced harness with only rank and arm order changed."""
import hashlib,json,sys,tempfile
from pathlib import Path
src=(Path(__file__).resolve().parent.parent/'data-v2-two-pack-demand/demand.py').read_bytes();assert hashlib.sha256(src).hexdigest()=='551c4c2a23f178f7c1177892a04d37b1614858c3526d2d730acf30513b97d671';s=src.decode()
for a,b in [('rank=2,world=8','rank=5,world=8'),("('native','two','two','native')","('two','native','native','two')")]:
    assert s.count(a)==1;s=s.replace(a,b)
out=Path(sys.argv[3]);assert not out.exists()
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'rank5.json';sys.argv[3]=str(p);exec(compile(s,'demand-rank5.py','exec'),{});r=json.loads(p.read_text())
assert [x['arm'] for x in r['rows']]==['two','native','native','two'];r['rank']=5;r['pooled']={}
for arm in ('native','two'):
    rows=[x for x in r['rows'] if x['arm']==arm];req=len(rows)*r['requests'];hits=sum(x['hits'] for x in rows);a=sum(sum(x['extra'][6:8]) for x in rows);v=sum(sum(x['extra']) for x in rows);c=sum(sum(x['combined'][6:8]) for x in rows)
    r['pooled'][arm]=dict(requests=req,hits=hits,misses=req-hits,combined_arguments_per_request=c/req,extra_arguments_per_hit=a/hits if hits else None,extra_valid_per_hit=v/hits if hits else None)
print(r['pooled']);
with out.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
