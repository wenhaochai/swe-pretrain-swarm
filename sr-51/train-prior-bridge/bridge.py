"""Change the fitted marginal during all-token training, not during argument scoring."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent.parent/'inkling2-eb-bigram'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'screen.py')=='b403c774e7cb644254687ed17da6d10c462c3b32b0fe645e3fa41ac2e45f8aed'
sys.path.insert(0,str(base));import screen as S
torch=S.torch
PINS={2:('a237f31cf3010cbebd61ff06d65e236665b015041c1cb2aacd4b412b3a071709','3270b1cea9db904fc0e5e8eda3863a2d45d155e9c1f92e4e1c5cb38cbb62295d'),3:('5e35eeb37aed70a39a644b2a14eb080bb3388f7d41ffd3a68c0223fd8cbfd455','989f926ed5577dc7ad988b2d828a8e04fec9b5cf1156a6f8f4a91c72ec9d253f')}


def shift(rows,logp):
    counts=np.bincount(rows[:,1:].ravel(),minlength=len(logp));p=np.exp(logp.astype(np.float64));p/=p.sum()
    q=(counts+len(p)*p)/(counts.sum()+len(p));return torch.from_numpy(np.log(q/p).astype(np.float32))


def hook(delta,calls):
    def apply(z,left,table):
        assert table is None
        if torch.is_inference_mode_enabled(): calls[1]+=1;return z
        calls[0]+=1;return z+delta
    return apply


def test():
    p=np.log([.25,.75]);d=shift(np.array([[1,0,0,0]]),p);np.testing.assert_allclose(np.exp(p+d.numpy()),[.7,.3],rtol=1e-6)
    z=torch.zeros(2,2);n=[0,0];f=hook(d,n);assert torch.equal(f(z,None,None),z+d)
    with torch.inference_mode(): assert f(z,None,None) is z
    assert n==[1,1]


def run(root,out,s):
    src=root/f'{s}-control';old=src/f's{s}t0.json';inp=src/'inputs.json';assert (sha(inp),sha(old))==PINS[s]
    out.mkdir(exist_ok=False);meta=json.loads(inp.read_text());key=f'rows{s}'
    for name in ('data.npz','inputs.json'): (out/name).symlink_to((src/name).resolve())
    with np.load(src/'data.npz',allow_pickle=False) as z:
        rows=z[key];bias=z['bias'];assert rows.shape==(384,128) and S.digest(rows)==meta['hashes'][key] and S.digest(bias)==meta['hashes']['bias'];delta=shift(rows,bias)
    n=[0,0];old_adjust=S.adjust;S.adjust=hook(delta,n)
    try:S.arm(out,s,0)
    finally:S.adjust=old_adjust
    assert n==[384*4,sum(r[3] for r in meta['layout'])];c,t=[json.loads(p.read_text()) for p in (old,out/old.name)];assert c['init']==t['init'] and c['rows']==t['rows']==meta['hashes'][key]
    bits=np.array([c['bits'],t['bits']]);nb=np.array(meta['layout'])[:,0];a,b=bits.sum(1)/nb.sum();S.save(out/'comparison.json',dict(seed=s,control=a,bridge=b,delta=b-a,wins=int((bits[1]<bits[0]).sum()),calls=n));print((out/'comparison.json').read_text())

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
