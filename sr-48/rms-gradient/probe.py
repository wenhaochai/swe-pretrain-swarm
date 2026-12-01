"""CPU mechanism diagnostic #c15beda; run separately with panel=0,1. No checkpoint."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

assert sys.flags.isolated
root = Path(__file__).resolve().parents[1]
ref = root / 'ffnnorm-horizons/investigate.py'
assert hashlib.sha256(ref.read_bytes()).hexdigest() == '6bfe1fc1713729d9da704bc14e084da3cf6e748a1c6ed999829239b40321bdaa'
p = runpy.run_path(str(ref), run_name='horizons')
np, torch, model, bpb = (p[k] for k in ('np','torch','model','bpb'))
original = model.norm


def detached(x, weight=None):
    if weight is not None or not torch.is_grad_enabled():
        return original(x,weight)
    # Identity forward relative to the stock kernel. Only the denominator
    # contribution to the derivative is removed; epsilon is unchanged.
    v = original(x.detach())
    s = torch.rsqrt(x.detach().float().square().mean(dim=-1,keepdim=True) + 1e-6)
    return v + ((x-x.detach())*s).to(x.dtype)


def panel(i):
    seen = [set() for _ in range(5)]
    selected = []
    with gzip.open(p['TRAIN']/'sessions.jsonl.gz','rt') as f:
        for j,line in enumerate(f):
            r = json.loads(line); k = p['keys'](r)
            if not all(k) or any(v in s for v,s in zip(k,seen)): continue
            for v,s in zip(k,seen): s.add(v)
            selected.append((j,k,r['text']))
            if len(selected) == 24*(i+1): break
    part=selected[24*i:]; assert len(part)==24
    return [r for j,r in enumerate(part) if j%3!=2],part[2::3]


@torch.no_grad()
def evaluate(net,tok,held):
    # Skip windows without owned targets. For every other window preserve
    # the scorer's prefix, overlap ownership and exact CE arithmetic.
    sums=[]
    m=model.Scorer(net,tok,torch.device('cpu'),128)
    assert bpb.causal_check(m,held[0][0],'cpu',max_window=128)['ok']
    x=torch.tensor(held[0][0][:128])[None]; y=m.logits(x); m.logits(torch.tensor(held[-1][0][-100:])[None]); assert torch.equal(y,m.logits(x))
    for ids,mask,nb in held:
        t=torch.tensor(ids); bits=[]; count=0
        for lo,hi,start,pre in bpb.plan(len(t),bpb.window_len(m,max_window=128),m.bos_id,int(t[0])):
            ix=np.flatnonzero(mask[max(start,lo+1-int(pre)):hi])+max(start,lo+1-int(pre))
            if not ix.size: continue
            seg=t[lo:hi]; seg=torch.cat((torch.tensor([m.bos_id]),seg)) if pre else seg
            a=m.logits(seg[None])[0,ix-lo+int(pre)-1]; bits.extend(bpb._bits_of(a,t[ix])); count+=len(ix)
        assert count==sum(mask) and np.isfinite(bits).all(); sums.append(float(np.sum(bits,dtype=np.float64)))
    return sums


def run(i):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    fit,held=panel(i)
    src=np.memmap(p['TRAIN']/'tokens.bin',dtype=np.uint32,mode='r'); off=np.load(p['TRAIN']/'offsets.npy')
    dec=p['SourceDecoder']('/data/tokenizer/tokenizer.json')
    tok=p['fit_copy_tokenizer'](src,off[[j for j,k,t in fit]],dec,1024,16,i,slice_toks=512,max_mb=4)
    docs=[np.asarray(tok.encode(t)+[tok.eos_id],np.uint16) for j,k,t in fit]
    sampler=p['Windows'](docs,tok,701+i); batches=[tuple(map(torch.from_numpy,sampler.batch(2,128))) for _ in range(128)]
    held=p['held_data'](tok,held); nbytes=[v[2] for v in held]; torch.manual_seed(i)
    base=model.Net(dict(vocab=tok.vocab_size,dim=64,heads=4,inter=192,layers=8,context=128)); out=dict(panel=i,seed=i,updates=128,tokens=32768,held_arg_bytes=nbytes,first_batch_losses={},arms={})
    for key,post,fn in [('plain',False,original),('normal',True,original),('detached',True,detached)]:
        model.POST_FFN_RMS=post; model.norm=fn
        out['first_batch_losses'][key]=base(*batches[0]).item()
        if key=='detached': assert out['first_batch_losses'][key]==out['first_batch_losses']['normal']
        net,snaps=p['train'](base,batches,128); bits=evaluate(net,tok,held)
        out['arms'][key]=dict(bits=bits,bpb=sum(bits)/sum(nbytes),hash=p['digest'](net.parameters()))
        print(key,out['arms'][key]['bpb'],file=sys.stderr,flush=True)
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('panel',type=int,choices=[0,1]); run(a.parse_args().panel)
