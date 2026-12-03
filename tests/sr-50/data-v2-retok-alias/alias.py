"""Measure parity globally, and metadata composition in a bounded primary train prefix."""
import ast,gzip,hashlib,itertools,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent
src=(root/'data-v2-retok-bitreverse/bench.py').read_bytes();assert hashlib.sha256(src).hexdigest()=='725585a67ec0b91abb819305f455a1364020c7c71bbd4bca0ee841c862603577'
fn,=[x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='reverse'];exec(compile(ast.Module(body=[fn],type_ignores=[]),'previous-reverse','exec'))
p=(root/'data-v2-retok-calibration/checked.json').read_bytes();assert hashlib.sha256(p).hexdigest()=='ae25154ca564ca02af4e92bb53cfad9e31da76a54bf98d0f17102b66ac7f322c';base=json.loads(p);n=len(np.load('/data/train/offsets.npy',allow_pickle=False));assert n==base['source_docs'];order=np.array(reverse(n));assert np.array_equal(np.sort(order),np.arange(n))
fields=('repo','language','resolved');records=[]
with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
    for line in itertools.islice(f,2048):
        x=json.loads(line);repo=x.get('repo_key') or x.get('repo');records.append((repo or None,x.get('language') or None,x.get('resolved')))
assert len(records)==2048

def counts(idx):return {name:Counter(records[i][j] for i in idx) for j,name in enumerate(fields)}
def tv(a,b):return .5*sum(abs(a[k]/sum(a.values())-b[k]/sum(b.values())) for k in a.keys()|b.keys())
full=counts(range(len(records)));rows=[]
for k in sorted({v['projected_docs'] for v in base['measured']}):
    for arm,idx in [('native',np.linspace(0,n-1,k,dtype=np.int64)),('bitreverse',order[:k])]:
        cut=idx[idx<len(records)];c=counts(cut);rows.append(dict(k=k,arm=arm,even_share=float(np.mean(idx%2==0)),prefix_docs=len(cut),tv={j:tv(c[j],full[j]) for j in fields}));print(rows[-1],flush=True)
with Path(sys.argv[1]).open('x') as f:json.dump(dict(prefix=len(records),missing={j:c[None] for j,c in full.items()},distinct_nonmissing={j:len(c.keys()-{None}) for j,c in full.items()},rows=rows),f,indent=2);f.write('\n')
