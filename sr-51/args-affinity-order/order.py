"""Matched TRAIN-only window-order experiment. No content or targets are replaced."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent.parent
screen=base/'inkling2-eb-bigram'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(screen/'screen.py')=='b403c774e7cb644254687ed17da6d10c462c3b32b0fe645e3fa41ac2e45f8aed'
sys.path.insert(0,str(screen));import screen as S


def order(rows,logp,block=16):
    targets=rows[:,1:];v=len(logp);counts=np.bincount(targets.ravel(),minlength=v);assert len(counts)==v
    logq=np.log((counts+1.)/(counts.sum()+v));affinity=(logp.astype(np.float64)-logq)[targets].mean(1)
    perm=np.concatenate([i+np.argsort(-affinity[i:i+block],kind='stable') for i in range(0,len(rows),block)])
    assert np.array_equal(np.sort(perm),np.arange(len(rows))) and np.array_equal(perm//block,np.arange(len(rows))//block)
    return perm,affinity


def test():
    rows=np.array([[0,1,1],[0,2,2],[1,1,1],[0,0,0],[0,1,2]])
    ix,_=order(rows,np.log([.1,.2,.7]),3);assert ix.tolist()==[1,0,2,4,3]


def run(src,out,seed):
    inp=src/'inputs.json';old=src/f's{seed}t0.json';assert sha(inp)=='310cc1f9fb8a0a2123ee9d0f8275afdd47dc6426ee048d670e4f7adb83772925'
    assert sha(old)==('fc3662ab0b171f9c0a07a79e64f18932cd280d32fcf175d13a828b65b6034b91','0a67e2bcc58455c35319d00a4a860776604f0999b8ff9c58452c3d15d1d3efb5')[seed]
    meta=json.loads(inp.read_text());out.mkdir(parents=True,exist_ok=False);key=f'rows{seed}'
    with np.load(src/'data.npz',allow_pickle=False) as raw:arrays={k:raw[k] for k in raw.files}
    assert {k:S.digest(z) for k,z in arrays.items()}==meta['hashes']
    rows=arrays[key];ix,affinity=order(rows,arrays['bias']);ordered=rows[ix];assert np.array_equal(ordered[np.argsort(ix)],rows)
    arrays[key]=ordered;original=meta['hashes'][key];meta['hashes'][key]=S.digest(ordered);assert original!=meta['hashes'][key]
    np.savez(out/'data.npz',**arrays);S.save(out/'inputs.json',meta);S.arm(out,seed,0)
    a,b=[json.loads(x.read_text()) for x in (old,out/old.name)];assert a['init']==b['init'] and a['rows']==original and b['rows']==meta['hashes'][key]
    bits=np.array([a['bits'],b['bits']]);assert np.isfinite(bits).all();nb=int(np.array(meta['layout'])[:,0].sum());x,y=bits.sum(1)/nb
    r=dict(seed=seed,control=x,treatment=y,delta=y-x,wins=int((bits[1]<bits[0]).sum()),bytes=nb,moved=int((ix!=np.arange(len(ix))).sum()),order_hash=S.digest(ix));S.save(out/'comparison.json',r);print(r,flush=True)

if __name__=='__main__':
    S.torch.set_num_threads(1);S.torch.set_num_interop_threads(1);test()
    if len(sys.argv)>1:run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
