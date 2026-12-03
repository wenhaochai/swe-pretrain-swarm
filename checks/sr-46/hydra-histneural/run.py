"""Matched, train-only histogram readouts; invoke with pinned CPU and python -IB."""
import collections
import hashlib
import json
from pathlib import Path

ORDERS = (1, 2, 4, 8)

def hist_rows(inputs, targets, eos):
    """Yield (neural coefficient, empirical target component, cap flag)."""
    seen = {}
    tail = ()
    for x, target in zip(map(int, inputs), map(int, targets), strict=True):
        if x == eos:
            seen.clear()
            tail = ()
            yield 1., 0., False
            continue
        for k in ORDERS:
            if len(tail) >= k:
                key = tail[-k:]
                if key not in seen:
                    seen[key] = [0, collections.Counter()]
                entry = seen[key]
                entry[0] += 1
                entry[1][x] += 1
        tail = (tail + (x,))[-8:]
        empirical, denom_product = 0., 1
        for k in ORDERS:
            entry = seen.get(tail[-k:]) if len(tail) >= k else None
            den, hit = (entry[0], entry[1][target]) if entry else (0, 0)
            empirical = (hit + 4 * empirical) / (den + 4)
            denom_product *= den + 4
        # A=4**4/product; use integers for the strict threshold at A=1/5.
        yield 256 / denom_product, empirical, denom_product > 5*256


def hist_probs(p, A, B, active):
    uncapped = A*p + B
    capped = uncapped.clone()
    capped[active] = .2*p[active] + (.8/(1-A[active]))*B[active]
    return uncapped, capped

prior = Path('/workspace/hydra-conflictconfirm46')
harness = (prior/'run.py').read_bytes()
assert hashlib.sha256(harness).hexdigest()=='a7f18566b64387cbdd78e791177fc36b347191b8e8a13e357ba6f7f3a6a71941'
# Reuse selection, tokenizer, fit data, RNG schedule, optimizer and thread guards verbatim.
exec(harness.decode().split(';arms=[\'raw\'')[0]); ref_path=prior/f'{seed}.json'
ref=json.loads(pinned(ref_path,{46211:'993dd95ddd908eb5e1dcb0a5815a8da6a874dc7e77ba81a63d80aa65fb5e3c14',46212:'c9357cd555e5f9264a2d790513c03cfe0120efb16635710e6266b9b8aa72009d'}[seed]))
assert s.selection==ref['selection']
panel=s.fresh_panel
counts=dict(arg_bytes=[nb for _,_,nb in panel],arg_targets=[int(mask[1:].sum()) for _,mask,_ in panel],other_targets=[int(((~mask[1:])&(seq[1:]!=eos)).sum()) for seq,mask,_ in panel]);assert counts==ref['denominators']['fresh']
for key in ('per_repo_bytes','per_repo_targets'):r.pop(key)
arms=('raw','conflict_only','uncapped','cap80')
r.update(seed=seed,seeds=[seed],cpu=cpu,steps=256,arms=arms,history_sha=sha(ref_path),selection=s.selection,denominators=counts)
print(seed,'starting training',flush=True)
@torch.inference_mode()
def score():
    sums={a:{'arg_bits':[],'other_bits':[]} for a in arms};activated={'arg_bits':[],'other_bits':[]}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None];target=xi[0,1:];am=torch.from_numpy(mask[1:]);om=(~am)&(target!=eos)
        nll=F.cross_entropy(logits(m,xi[:,:-1]).transpose(1,2),target[None],reduction='none')[0].double()
        vals=np.asarray(list(choices(seq[:-1],eos)));conf=torch.tensor(vals[:,2]);active=conf!=0;hit=torch.tensor(vals[:,0])==target
        mix={}
        for w0 in (.2,.8):
            lb=-nll+math.log(1-w0);mix[w0]=torch.where(active,-torch.where(hit,torch.logaddexp(lb,torch.full_like(lb,math.log(w0))),lb),nll)
        A,B,cap=zip(*hist_rows(seq[:-1],seq[1:],eos));A=torch.tensor(A,dtype=torch.float64);B=torch.tensor(B,dtype=torch.float64);cap=torch.tensor(cap)
        u,c=hist_probs((-nll).exp(),A,B,cap)
        assert ((u>0)&(c>0)&(u<=1+1e-15)&(c<=1+1e-15)).all()
        losses=dict(raw=nll,conflict_only=torch.where(conf==3,mix[.2],mix[.8]),uncapped=-u.log(),cap80=-c.log())
        for key,sel in [('arg_bits',am),('other_bits',om)]:
            activated[key].append(int(cap[sel].sum()))
            for a in arms:sums[a][key].append(float((losses[a]/math.log(2))[sel].sum()))
    return sums,activated
loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval();age=str(step);z,act=score()
    assert all(z[a]==ref['runs'][age][a] for a in ('raw','conflict_only'))
    assert r.setdefault('cap_activated',act)==act
    r['runs'][age]=z;save();print(seed,age,'raw/conflict exact',flush=True)
''');assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
