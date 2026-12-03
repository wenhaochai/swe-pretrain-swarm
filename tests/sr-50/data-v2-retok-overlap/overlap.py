"""Membership at timing-derived counts; no data read except primary source offsets."""
import hashlib,itertools,json,sys
from pathlib import Path
import numpy as np

parent=Path(__file__).resolve().parent.parent/'data-v2-retok-calibration/checked.json'
assert hashlib.sha256(parent.read_bytes()).hexdigest()=='ae25154ca564ca02af4e92bb53cfad9e31da76a54bf98d0f17102b66ac7f322c'
base=json.loads(parent.read_text());off=np.load('/data/train/offsets.npy',allow_pickle=False);length=off[:,1].astype(np.int64)-off[:,0];n=len(off);assert n==base['source_docs'] and np.all(length>=0)

def membership(k):
    idx=np.linspace(0,n-1,k,dtype=np.int64) if k<n else np.arange(n,dtype=np.int64)
    assert len(idx)==k and idx[0]==0 and idx[-1]==n-1 and np.all(np.diff(idx)>0)
    mask=np.zeros(n,bool);mask[idx]=True;return mask

def compare(a,b):
    x,y=membership(a),membership(b);both=x&y;either=x|y;i=int(both.sum());u=int(either.sum());assert i+u==a+b
    return dict(a=a,b=b,common=i,union=u,shorter_coverage=i/min(a,b),jaccard=i/u,source_token_jaccard=float(length[both].sum()/length[either].sum()))

k=[v['projected_docs'] for v in base['measured']];result=dict(pairs=[compare(a,b) for a,b in itertools.combinations(k,2)],one_fewer=[compare(a,a-1) for a in sorted(set(k))]);print(json.dumps(result,indent=2))
with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
